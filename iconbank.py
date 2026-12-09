# -*- coding: utf-8 -*-
"""
iconbank.py —— 本地自扩增 APP 图标库（纯 CPU）。

设计目标：一次播种，长期使用中自动生长。

  1. 播种   bootstrap  从开始菜单/运行进程抽出本机已装 App 的真实图标，命名入库
  2. 匹配   query      截图里的小图块 → 归一化 → dHash 预筛 + NCC/颜色打分 → 名字
  3. 留存   add_pending 认不出的图块按 dHash 去重后存为「待确认」，同一图块只留一份并计数
  4. 入库   label      人工给一个名字，永久生效；也可 add() 直接喂图
  5. 演进   variants   高置信命中时把新样本收为同一名字的变体（上限 6），
                       自动适配不同 DPI、深浅色主题、图标版本更新

库结构：
  iconbank/
    index.json          元数据（条目、变体、待确认）
    icons/<key>_<n>.png 变体图，32x32
    pending/<key>.png   待确认图块

关键归一化：先按「内容外接框」裁掉留白，再强制缩到 32x32。
库图和查询图走完全相同的处理，因此对背景色、内边距、缩放都不敏感。
"""
import hashlib
import json
import os
import time

import cv2
import numpy as np

SIZE = 32
DEFAULT_THRESHOLD = 0.82
DEFAULT_GATE = 24
MAX_VARIANTS = 6


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    """cv2.imread 在 Windows 上读不了中文路径，统一走 imdecode。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_u(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def prep_full(patch, size=SIZE, trim=True):
    """
    图块归一化，同时返回「哪些像素属于图标本体」的掩码。

    掩码是背景无关性的关键：库图从 RGBA 取 alpha，截图图块从"与边缘背景的色差"取，
    之后比对只在库图的掩码内进行——任务栏底色、透明底这类差异彻底不参与打分。
    """
    if patch is None or patch.size == 0:
        return None
    img = patch
    mask = None

    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        ys, xs = np.where(alpha > 32)
        if len(xs) < 4:
            return None
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        crop = img[y1:y2, x1:x2]
        a = crop[:, :, 3:4].astype(np.float32) / 255.0
        rgb = crop[:, :, :3].astype(np.float32)
        body = (rgb * a + 128.0 * (1 - a)).astype(np.uint8)
        mask = crop[:, :, 3] > 32
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = img[:, :, :3]

        border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
        bg = np.median(border, axis=0)
        diff = np.abs(img.astype(np.int16) - bg).sum(axis=2)
        content = diff > 45
        # 背景占比足够高才裁剪；图块若已紧贴内容，再裁一次会把主体当背景切掉
        if trim and 1.0 - float(content.mean()) >= 0.20:
            ys, xs = np.where(content)
            if len(xs) < 4:
                return None
            pad = 1
            x1 = max(0, xs.min() - pad); x2 = min(img.shape[1], xs.max() + 1 + pad)
            y1 = max(0, ys.min() - pad); y2 = min(img.shape[0], ys.max() + 1 + pad)
            body = img[y1:y2, x1:x2]
            mask = content[y1:y2, x1:x2]
        else:
            body = img
            mask = content

    if body.shape[0] < 6 or body.shape[1] < 6:
        return None

    out = cv2.resize(body, (size, size), interpolation=cv2.INTER_AREA)
    mout = cv2.resize(mask.astype(np.uint8), (size, size),
                      interpolation=cv2.INTER_AREA) > 0.5
    if mout.sum() < 64:
        mout[:] = True
    return out, mout


def _pack(bgr, mask):
    """把掩码存进 alpha 通道，使入库图的再加载结果与原归一化完全一致（幂等）。"""
    a = (mask.astype(np.uint8) * 255)
    return np.dstack([bgr, a])


def prep(patch, size=SIZE, trim=True):
    r = prep_full(patch, size, trim=trim)
    return None if r is None else r[0]


def dhash(norm):
    """标准 64 位 dHash：8x8 水平梯度符号位。仅用于快速预筛，不承担判定。"""
    g = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    r = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (r[:, 1:] > r[:, :-1]).flatten()[:64]
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def _content_mask(bgr):
    """图块内"属于图标本身"的像素：与边缘背景色差异明显的部分。"""
    border = np.concatenate([bgr[0, :], bgr[-1, :], bgr[:, 0], bgr[:, -1]])
    bg = np.median(border, axis=0)
    d = np.abs(bgr.astype(np.int16) - bg).sum(axis=2)
    m = d > 45
    if m.mean() < 0.06:
        m[:] = True
    return m


def score_pair(a, b, mask=None):
    """
    0~1 相似度。mask 给出「该在哪些像素上比较」，由库图提供，
    因此库图背景与截图背景的差异不参与打分。
    """
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)

    m = mask if (mask is not None and mask.sum() >= 64) else None
    if m is None:
        m = _content_mask(a) | _content_mask(b)
        if m.sum() < 96:
            m = np.ones_like(ga, dtype=bool)

    x, y = ga[m], gb[m]
    sx, sy = x.std(), y.std()
    if sx < 1e-3 or sy < 1e-3:
        ncc = 1.0 if abs(x.mean() - y.mean()) < 14 else 0.0
    else:
        ncc = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))

    ha, hb = _hist(a), _hist(b)
    col = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
    if np.isnan(col):
        col = 0.0
    return float(np.clip(0.78 * ncc + 0.22 * max(0.0, col), -1.0, 1.0))


def _hist(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
    return h


def vec_of(norm, mask, dim=8):
    """
    把 32x32 图标压成定长特征向量，供矩阵化粗筛。

    掩码内 8x8 分块均值（背景像素不参与）+ 内容主色 3 维，共 67 维。
    去均值并 L2 归一化后，点积即余弦相似度——一次矩阵乘就能比完全库。
    """
    g = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    b = norm.shape[0] // dim
    gm = (g * mask).reshape(dim, b, dim, b).mean(axis=(1, 3))
    mm = mask.astype(np.float32).reshape(dim, b, dim, b).mean(axis=(1, 3))
    fill = float(g[mask].mean()) if mask.any() else 0.5
    v = np.where(mm > 1e-6, gm / np.maximum(mm, 1e-6), fill).ravel()

    if mask.any():
        px = norm[mask].astype(np.float32) / 255.0
        col = px.mean(axis=0)
    else:
        col = np.array([0.5, 0.5, 0.5], np.float32)

    v = v - v.mean()
    nrm = np.linalg.norm(v)
    if nrm > 1e-6:
        v = v / nrm
    col = (col - col.mean()) * 0.5
    cn = np.linalg.norm(col)
    if cn > 1e-6:
        col = col / cn * 0.5
    return np.concatenate([v, col]).astype(np.float32)


VEC_DIM = 67


FILE_TYPE_RULES = [
    ("表格", [".xlsx", ".xls", ".csv", ".xlsm", ".tsv"]),
    ("文档", [".docx", ".doc", ".pdf", ".txt", ".md", ".rtf", ".pptx", ".ppt", ".odt"]),
    ("图片", [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".psd", ".ai", ".svg", ".fig"]),
    ("音视频", [".mp4", ".mkv", ".avi", ".mov", ".mp3", ".wav", ".flac", ".m4a"]),
    ("压缩包", [".zip", ".rar", ".7z", ".tar", ".gz"]),
    ("程序", [".exe", ".msi", ".bat", ".ps1", ".py", ".js", ".lnk"]),
]

CATEGORY_RULES = [
    ("浏览器", ["chrome", "edge", "firefox", "browser", "浏览器", "opera", "brave",
                "safari", "chromium", "vivaldi"]),
    ("通讯社交", ["wechat", "微信", "telegram", "discord", "slack", "whatsapp", "qq",
                  "钉钉", "dingtalk", "飞书", "feishu", "lark", "outlook", "邮件", "mail",
                  "teams", "zoom", "会议"]),
    ("办公文档", ["word", "excel", "powerpoint", "office", "wps", "onenote", "acrobat",
                  "pdf", "notion", "typora", "obsidian", "xmind", "visio", "思维导图",
                  "文档", "表格", "演示"]),
    ("开发工具", ["visual studio", "vscode", "python", "git", "adb", "terminal", "终端",
                  "powershell", "cmd", "docker", "postman", "navicat", "idea", "pycharm",
                  "node", "bash", "conhost", "debug", "verifier", "windbg", "dotnet",
                  "java", "cmake", "mingw", "7-zip", "winrar", "bandizip", "压缩",
                  "notepad", "vim", "emacs", "dbg"]),
    ("图像设计", ["photoshop", "illustrator", "figma", "sketch", "blender", "paint",
                  "画图", "snipaste", "截图", "gimp", "inkscape", "canva", "设计"]),
    ("媒体影音", ["vlc", "potplayer", "music", "音乐", "video", "视频", "播放",
                  "spotify", "netflix", "audacity", "obs", "剪映", "相册", "照片"]),
    ("系统工具", ["settings", "设置", "control", "控制面板", "task manager", "任务管理器",
                  "disk", "磁盘", "device manager", "regedit", "system", "security",
                  "defender", "防火墙", "cpu-z", "gpu-z", "aida", "hwinfo", "驱动",
                  "character map", "计算器", "calculator", "appframe", "applicationframe",
                  "此电脑", "回收站", "资源管理器", "explorer"]),
    ("游戏", ["steam", "epic", "game", "游戏", "riot", "battle.net", "wegame"]),
    ("网络工具", ["vpn", "clash", "v2ray", "wireguard", "tailscale", "ftp", "putty",
                  "xshell", "winscp", "远程", "rdp", "网络", "wifi"]),
    ("云盘同步", ["onedrive", "dropbox", "百度网盘", "阿里云盘", "坚果云",
                  "google drive", "icloud", "网盘"]),
    ("购物电商", ["京东", "淘宝", "天猫", "拼多多", "美团", "饿了么", "苏宁", "唯品会",
                  "亚马逊", "amazon", "taobao", "tmall", "pinduoduo", "shoppe",
                  "闲鱼", "购物", "商城", "外卖"]),
    ("出行地图", ["高德", "百度地图", "腾讯地图", "滴滴", "12306", "航旅",
                  "携程", "飞猪", "地图", "导航", "出行", "打车", "map"]),
    ("金融支付", ["支付宝", "alipay", "云闪付", "钱包", "wallet", "银行",
                  "工商", "招商", "建设银行", "pay", "记账"]),
    ("短视频社区", ["抖音", "快手", "bilibili", "哔哩", "小红书", "微博",
                    "youtube", "视频号", "知乎", "头条", "贴吧"]),
]


def guess_category(name, kind=None):
    """按文件名后缀优先、再按关键词猜分类。不确定就返回「未分类」。"""
    if not name:
        return "未分类"
    low = str(name).lower()
    for cat, exts in FILE_TYPE_RULES:
        if any(low.endswith(e) for e in exts):
            return cat
    for cat, keys in CATEGORY_RULES:
        if any(k in low for k in keys):
            return cat
    if kind == "folder":
        return "文件夹"
    return "未分类"


def label_meta(labels, at=None):
    """把标签数组转成「标签 -> 写入日期」的映射，供数据库追溯时效性。"""
    at = at or _now()
    out = {}
    for t in labels or []:
        out[str(t)] = at
    return out


def guess_labels(name, category=None):
    """分类标签：分类本身 + 文件后缀 + 关键词，供下游做粗筛。"""
    lab = []
    if category:
        lab.append(category)
    if not name:
        return lab
    low = str(name).lower()
    for cat, exts in FILE_TYPE_RULES:
        for e in exts:
            if low.endswith(e):
                lab.append(e.lstrip("."))
    for cat, keys in CATEGORY_RULES:
        if cat == category:
            for k in keys:
                if k in low and len(k) >= 2:
                    lab.append(k)
    return sorted(set(lab))


class IconBank:
    def __init__(self, root="iconbank", threshold=DEFAULT_THRESHOLD,
                 gate=DEFAULT_GATE, topk=6, full_scan_max=400):
        self.root = root
        self.threshold = threshold
        self.gate = gate
        self.topk = topk
        self.full_scan_max = full_scan_max
        self.index_path = os.path.join(root, "index.json")
        self.icons_dir = os.path.join(root, "icons")
        self.pending_dir = os.path.join(root, "pending")
        self.index = {"version": 2, "size": SIZE, "entries": [], "pending": []}
        self._cache = []
        self._vecs = None
        self._vec_rows = []
        self._vec_dirty = True
        self._variant_cache = {}
        self.load()

    # ---------------------------------------------------------- 持久化
    def load(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                self.index = json.load(f)
        self.index.setdefault("entries", [])
        self.index.setdefault("pending", [])
        # 兼容旧格式：variants 曾是纯路径字符串，统一升级为带标签的字典
        migrated = False
        for e in self.index["entries"]:
            vs = []
            for v in e.get("variants", []):
                if not isinstance(v, dict):
                    migrated = True
                    v = {"file": v, "tags": ["默认"]}
                vs.append(v)
            e["variants"] = vs
            e.setdefault("aliases", [])
            if not e.get("last_seen"):
                e["last_seen"] = e.get("updated") or e.get("created")
            # 分类规则会持续扩充，所以「未分类」也要参与重算
            if not e.get("category") or e.get("category") == "未分类":
                nc = guess_category(e.get("name"), e.get("kind"))
                if nc != e.get("category"):
                    migrated = True
                e["category"] = nc
            if not e.get("label_meta") and e.get("labels"):
                migrated = True
                e["label_meta"] = label_meta(e["labels"], e.get("created"))
            if not e.get("labels") or e.get("labels") == ["未分类"]:
                nl = guess_labels(e.get("name"), e["category"])
                if nl != e.get("labels"):
                    migrated = True
                e["labels"] = nl
        os.makedirs(self.icons_dir, exist_ok=True)
        os.makedirs(self.pending_dir, exist_ok=True)
        self._rebuild_cache()
        if migrated:
            self.save()

    def save(self):
        os.makedirs(self.root, exist_ok=True)
        tmp = self.index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.index, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.index_path)
        self._vec_dirty = True

    # ---------------------------------------------------------- 向量索引
    @property
    def _vecs_path(self):
        return os.path.join(self.root, "vectors.npy")

    @property
    def _vecmap_path(self):
        return os.path.join(self.root, "vectors.json")

    def _load_vec_index(self):
        """优先用磁盘上的预计算矩阵，避免每次启动都解码所有 PNG。"""
        if getattr(self, "_vec_dirty", True):
            return False
        if not (os.path.exists(self._vecs_path) and os.path.exists(self._vecmap_path)):
            return False
        try:
            if os.path.getmtime(self._vecs_path) < os.path.getmtime(self.index_path):
                return False
            with open(self._vecmap_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
            m = np.load(self._vecs_path, mmap_mode="r")
            if m.shape[0] != len(rows):
                return False
            self._vecs = m
            self._vec_rows = rows
            return True
        except Exception:
            return False

    def _build_vec_index(self):
        rows, vecs = [], []
        self._cache = []
        for e in self.index["entries"]:
            imgs, masks, tags = [], [], []
            for v in e.get("variants", []):
                p = os.path.join(self.root, v["file"])
                if not os.path.exists(p):
                    continue
                im = imread_u(p)
                if im is None:
                    continue
                r = prep_full(im)
                if r is not None:
                    imgs.append(r[0])
                    masks.append(r[1])
                    tags.append(v.get("tags", []))
            if not imgs:
                continue
            self._cache.append({"entry": e, "imgs": imgs, "masks": masks, "tags": tags})
            for i in range(len(imgs)):
                rows.append({"key": e["key"], "vi": i})
                vecs.append(vec_of(imgs[i], masks[i]))
        self._vec_rows = rows
        self._vecs = (np.vstack(vecs).astype(np.float32) if vecs
                      else np.zeros((0, VEC_DIM), np.float32))
        try:
            np.save(self._vecs_path, self._vecs)
            with open(self._vecmap_path, "w", encoding="utf-8") as f:
                json.dump(rows, f, ensure_ascii=False)
            self._vec_dirty = False
        except Exception:
            pass

    def _rebuild_cache(self):
        self._vec_dirty = True
        self._variant_cache = {}
        if self._load_vec_index():
            # 矩阵命中，只需懒加载条目元数据；PNG 留到验证阶段按需解码
            self._cache = []
            for e in self.index["entries"]:
                if not e.get("variants"):
                    continue
                self._cache.append({"entry": e, "imgs": None, "masks": None,
                                    "tags": [v.get("tags", []) for v in e["variants"]]})
        else:
            self._build_vec_index()

    def _get_variant(self, key, vi):
        """按需解码单个变体（带缓存），只对粗筛后的少数候选做。"""
        ck = (key, vi)
        if ck in self._variant_cache:
            return self._variant_cache[ck]
        e = next((x for x in self.index["entries"] if x["key"] == key), None)
        if e is None or vi >= len(e.get("variants", [])):
            return None
        p = os.path.join(self.root, e["variants"][vi]["file"])
        im = imread_u(p)
        r = prep_full(im) if im is not None else None
        self._variant_cache[ck] = r
        return r

    # ---------------------------------------------------------- 匹配
    def query(self, patch, gate_fallback=True, trim=None, topk=None):
        """
        两段式匹配：向量矩阵粗筛 -> 少量候选精细验证。

        粗筛是 (M,67) @ (2,67) 的一次矩阵乘，库大小几乎不影响耗时；
        精筛只对 topk 个候选做带掩码的 32x32 相关性，保证准确率不降。
        """
        norms = []
        for t in ((True, False) if trim is None else (trim,)):
            n = prep_full(patch, trim=t)
            if n is not None:
                norms.append(n)
        if not norms:
            return None, 0.0, None

        k = topk or self.topk
        if self._vecs is None or len(self._vec_rows) == 0:
            return None, 0.0, None

        q = np.stack([vec_of(n, m) for n, m in norms])          # (2, 67)
        sims = np.asarray(self._vecs) @ q.T                      # (M, 2)
        scores = sims.max(axis=1)
        n_take = min(k, scores.shape[0])
        idx = np.argpartition(-scores, n_take - 1)[:n_take]

        best = (None, 0.0, None)
        best_vi = 0
        self._last_match = None
        for i in idx:
            row = self._vec_rows[int(i)]
            r = self._get_variant(row["key"], row["vi"])
            if r is None:
                continue
            im, mk = r
            sc = max(score_pair(n, im, mk) for n, _ in norms)
            if sc > best[1]:
                e = next(x for x in self.index["entries"] if x["key"] == row["key"])
                best = (e["name"], sc, row["key"])
                best_vi = row["vi"]
        self._last_match = {"key": best[2], "vi": best_vi, "score": best[1]}

        if best[1] >= self.threshold:
            return best
        return None, best[1], best[2]

    def add_variant(self, key, patch, tags=None):
        """
        给同一个条目追加一个视觉变体。

        这就是「京东 618 版」「美团双十一版」这类需求的落点：
        名字不变，外形变了，作为同一实体的不同变体存下来，匹配时全部参与。
        """
        entry = next((e for e in self.index["entries"] if e["key"] == key), None)
        if entry is None:
            return None
        r = prep_full(patch)
        if r is None:
            return None
        norm, mask = r
        for v in entry.get("variants", []):
            d = self._get_variant(key, entry["variants"].index(v))
            if d and score_pair(norm, d[0], d[1]) > 0.985:
                return None

        n = len(entry.get("variants", []))
        fn = f"{key}_{n}.png"
        imwrite_u(os.path.join(self.icons_dir, fn), _pack(norm, mask))
        entry.setdefault("variants", []).append(
            {"file": f"icons/{fn}", "tags": list(tags or []), "added": _now()})
        entry["hits"] = int(entry.get("hits", 0)) + 1
        entry["updated"] = _now()
        if len(entry["variants"]) > MAX_VARIANTS:
            drop = entry["variants"].pop(0)
            try:
                os.remove(os.path.join(self.root, drop["file"]))
            except OSError:
                pass
        self.save()
        self._rebuild_cache()
        return f"icons/{fn}"

    def reinforce(self, key, patch, tags=None):
        return self.add_variant(key, patch, tags=tags) is not None

    # ---------------------------------------------------------- 入库
    def add(self, patch, name, source="manual", key=None,
            category=None, labels=None, kind=None, tags=None):
        r = prep_full(patch)
        if r is None:
            raise ValueError("图块无效，无法入库")
        norm, mask = r
        # key 只由图形本身决定：同图异名合并为别名，避免同名不同图产生一堆重复条目
        key = key or hashlib.sha1(norm.tobytes()).hexdigest()[:12]
        cat = category or guess_category(name, kind)
        lab = list(labels) if labels else guess_labels(name, cat)

        exists = next((e for e in self.index["entries"] if e["key"] == key), None)
        if exists:
            if name and name != exists.get("name"):
                al = exists.setdefault("aliases", [])
                if name not in al:
                    al.append(name)
            exists["category"] = exists.get("category") or cat
            exists["labels"] = sorted(set(exists.get("labels", [])) | set(lab))
            exists["kind"] = exists.get("kind") or kind
            exists["updated"] = _now()
            self.save()
            self._rebuild_cache()
            return key

        fn = f"{key}_0.png"
        imwrite_u(os.path.join(self.icons_dir, fn), _pack(norm, mask))
        self.index["entries"].append({
            "key": key, "name": name, "source": source,
            "category": cat, "labels": lab, "label_meta": label_meta(lab),
            "kind": kind, "aliases": [], "last_seen": _now(),
            "dhash": format(dhash(norm), "016x"),
            "variants": [{"file": f"icons/{fn}", "tags": list(tags or ["默认"]),
                          "added": _now()}],
            "hits": 0, "created": _now(), "updated": _now(),
        })
        self.index["pending"] = [p for p in self.index["pending"] if p["key"] != key]
        self.save()
        self._rebuild_cache()
        return key

    def remember(self, patch, name, source="scan", **kw):
        """
        解析过程中"顺手记住"一个图标：已在库则加命中计数，不在库则入库。
        这是让图标库随日常使用自动变全的入口。
        """
        if not name or not str(name).strip():
            return None
        name = str(name).strip()
        r = prep_full(patch)
        if r is None:
            return None

        # 先按视觉查库：同一个图标在不同底色/不同 DPI 下内容哈希会变，
        # 只靠哈希去重会把同一个图标反复建成新条目、hits 永远停在 0。
        _n, score, hit_key = self.query(patch)
        key = hit_key if (hit_key and score >= self.threshold) else \
            hashlib.sha1(r[0].tobytes()).hexdigest()[:12]
        exists = next((e for e in self.index["entries"] if e["key"] == key), None)
        if exists:
            exists["hits"] = int(exists.get("hits", 0)) + 1
            exists["updated"] = _now()
            exists["last_seen"] = _now()
            if name != exists.get("name"):
                al = exists.setdefault("aliases", [])
                if name not in al:
                    al.append(name)
            self.save()
            return key
        return self.add(patch, name, source=source, **kw)

    def lookup(self, patch):
        """给下游智能体用的单次查询：命中就返回完整元数据，未命中返回 None。"""
        name, score, key = self.query(patch)
        if not name:
            return None
        e = next((x for x in self.index["entries"] if x["key"] == key), None)
        if e is None:
            return None
        vi = (self._last_match or {}).get("vi", 0)
        vs = e.get("variants", [])
        vtag = vs[vi].get("tags", []) if vi < len(vs) else []
        return {
            "name": e.get("name"), "key": e["key"], "score": round(float(score), 3),
            "category": e.get("category"), "labels": e.get("labels", []),
            "kind": e.get("kind"), "aliases": e.get("aliases", []),
            "variant_index": vi, "variant_tags": vtag,
        }

    def export_dict(self, path=None):
        """导出一份纯查表字典，供智能体一次性载入内存后做快速比对。"""
        out = {}
        for e in self.index["entries"]:
            out[e["key"]] = {
                "name": e.get("name"), "category": e.get("category"),
                "labels": e.get("labels", []),
                "label_meta": e.get("label_meta", {}),
                "created": e.get("created"), "updated": e.get("updated"),
                "last_seen": e.get("last_seen"), "kind": e.get("kind"),
                "aliases": e.get("aliases", []), "hits": e.get("hits", 0),
                "variants": [v["file"] for v in e.get("variants", [])],
                "variant_tags": [v.get("tags", []) for v in e.get("variants", [])],
            }
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=1)
        return out

    def add_pending(self, patch, hint=None, position=None):
        """认不出的图块留档。同 dHash 只留一份，重复出现只加计数。"""
        r = prep_full(patch)
        if r is None:
            return None
        norm, mask = r
        dh = dhash(norm)
        pkey = format(dh, "016x")[:12]

        for p in self.index["pending"]:
            if p["key"] == pkey:
                p["count"] = int(p.get("count", 1)) + 1
                p["last_seen"] = _now()
                if position and len(p.setdefault("positions", [])) < 5:
                    p["positions"].append(position)
                self.save()
                return pkey

        imwrite_u(os.path.join(self.pending_dir, f"{pkey}.png"), _pack(norm, mask))
        self.index["pending"].append({
            "key": pkey, "name": hint, "count": 1,
            "file": f"pending/{pkey}.png",
            "first_seen": _now(), "last_seen": _now(),
            "positions": [position] if position else [],
        })
        self.save()
        return pkey

    def label_pending(self, key, name):
        p = next((x for x in self.index["pending"] if x["key"] == key), None)
        if p is None:
            raise KeyError(f"没有待确认条目 {key}")
        path = os.path.join(self.root, p["file"])
        im = imread_u(path)
        self.index["pending"] = [x for x in self.index["pending"] if x["key"] != key]
        self.add(im, name, source="confirmed", key=key)
        try:
            os.remove(path)
        except OSError:
            pass
        self.save()
        return key

    # ---------------------------------------------------------- 查询接口
    def stats(self):
        names = {}
        for e in self.index["entries"]:
            names[e["name"]] = names.get(e["name"], 0) + 1
        return {
            "entries": len(self.index["entries"]),
            "variants": sum(len(e.get("variants", [])) for e in self.index["entries"]),
            "pending": len(self.index["pending"]),
            "pending_hits": sum(int(p.get("count", 1)) for p in self.index["pending"]),
            "names": len(names),
        }

    def ls(self, only_pending=False):
        if only_pending:
            return sorted(self.index["pending"], key=lambda p: -int(p.get("count", 1)))
        return sorted(self.index["entries"], key=lambda e: e["name"].lower())


# ------------------------------------------------------------------ CLI
def _read_img(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def cmd_bootstrap(args):
    import subprocess
    import tempfile

    ps1 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "tools", "extract_icons.ps1")
    if not os.path.exists(ps1):
        raise SystemExit(f"缺少 {ps1}")

    tmp = tempfile.mkdtemp(prefix="iconboot_")
    print(f"[1/3] 扫描本机快捷方式与运行进程 -> {tmp}")
    r = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", ps1, "-OutDir", tmp, "-Limit", str(args.limit)],
        capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-800:])
        print(r.stderr[-800:])
        raise SystemExit("图标抽取失败")

    mf = os.path.join(tmp, "manifest.json")
    if not os.path.exists(mf):
        raise SystemExit("未生成 manifest.json")
    with open(mf, "r", encoding="utf-8-sig") as f:
        manifest = json.load(f)
    if isinstance(manifest, dict):
        manifest = [manifest]

    print(f"[2/3] 归一化并入库，共 {len(manifest)} 个候选")
    bank = IconBank(args.bank)
    added = failed = 0
    for rec in manifest:
        im = _read_img(os.path.join(tmp, rec["file"]))
        if im is None:
            failed += 1
            continue
        try:
            bank.add(im, str(rec["name"]).strip(), source="bootstrap")
            added += 1
        except Exception:
            failed += 1

    s = bank.stats()
    print(f"[3/3] 完成：入库 {added}，无效 {failed}")
    print(f"      库内 {s['entries']} 条目 / {s['variants']} 变体 / "
          f"{s['names']} 个名字，待确认 {s['pending']} 类")


def cmd_ls(args):
    bank = IconBank(args.bank)
    rows = bank.ls()
    if getattr(args, "category", None):
        rows = [e for e in rows if e.get("category") == args.category]
    if getattr(args, "name", None):
        rows = [e for e in rows if args.name in (e.get("name") or "")]
    for e in rows:
        al = e.get("aliases") or []
        extra = f" 别名{len(al)}" if al else ""
        print(f"{e['key']}  {e['name']:<26} [{e.get('category') or '未分类'}]"
              f"  v={len(e.get('variants', []))} hits={e.get('hits', 0)}{extra}")
    print(f"\n共 {len(rows)} 条")


def cmd_pending(args):
    bank = IconBank(args.bank)
    ps = bank.ls(only_pending=True)
    if not ps:
        print("没有待确认条目。")
        return
    print(f"{'key':<14}{'次数':<8}名字提示")
    for p in ps:
        print(f"{p['key']:<14}{p.get('count', 1):<8}{p.get('name') or '(未命名)'}")
    print("\n入库命令: python iconbank.py label <key> <名字>")


def cmd_label(args):
    bank = IconBank(args.bank)
    bank.label_pending(args.key, args.name)
    print(f"已入库: {args.key} -> {args.name}")


def cmd_add(args):
    bank = IconBank(args.bank)
    im = _read_img(args.image)
    if im is None:
        raise SystemExit(f"读不到图片 {args.image}")
    tags = [t.strip() for t in (args.tag or "").split(",") if t.strip()]
    try:
        k = bank.add(im, args.name, source="manual", tags=tags or None)
    except ValueError as exc:
        raise SystemExit(f"{exc}（纯色块、空白图都没有可比的图形内容）")
    print(f"已入库: {k} -> {args.name}  标签={tags or ['默认']}")


def cmd_variant(args):
    """给已有的名字加一个视觉变体，例如「京东 618 版」。"""
    bank = IconBank(args.bank)
    im = _read_img(args.image)
    if im is None:
        raise SystemExit(f"读不到图片 {args.image}")
    hits = [e for e in bank.index["entries"] if e.get("name") == args.name]
    if not hits:
        raise SystemExit(f"库里没有叫「{args.name}」的条目，先用 add 建一个")
    hits.sort(key=lambda e: -int(e.get("hits", 0)))
    tags = [t.strip() for t in (args.tag or "").split(",") if t.strip()]
    got = bank.add_variant(hits[0]["key"], im, tags=tags or ["变体"])
    if got is None and not os.path.exists(args.image):
        raise SystemExit(f"读不到图片 {args.image}")
    if got:
        print(f"已追加变体: {args.name} ({hits[0]['key']}) -> {got}  标签={tags}")
    else:
        print("该外形与已有变体几乎一致，未重复添加")


def cmd_bench(args):
    """测量查询速度：模拟一次屏幕上的 N 个图标。"""
    import time
    bank = IconBank(args.bank)
    if not bank._vec_rows:
        raise SystemExit("库是空的")
    rows = bank._vec_rows[: min(200, len(bank._vec_rows))]
    patches = []
    for r in rows:
        d = bank._get_variant(r["key"], r["vi"])
        if d:
            patches.append(d[0])
    if not patches:
        raise SystemExit("取不到样本")

    t0 = time.perf_counter()
    bank.query(patches[0])                       # 预热
    t1 = time.perf_counter()
    N = args.repeat
    for i in range(N):
        bank.query(patches[i % len(patches)])
    t2 = time.perf_counter()

    print(f"库规模 {len(bank._vec_rows)} 个变体 / {len(bank.index['entries'])} 条目")
    print(f"单次查询 {(t2 - t1) / N * 1000:.2f} ms  (预热 {(t1 - t0) * 1000:.1f} ms)")
    print(f"推算 10 个图标一行 {(t2 - t1) / N * 1000 * 10:.0f} ms")


def cmd_stats(args):
    bank = IconBank(args.bank)
    s = bank.stats()
    print(f"库路径: {os.path.abspath(args.bank)}")
    print(f"条目 {s['entries']} / 变体 {s['variants']} / 不同名字 {s['names']}")
    print(f"待确认 {s['pending']} 类，累计被遇到 {s['pending_hits']} 次")
    cats = {}
    for e in bank.index["entries"]:
        c = e.get("category") or "未分类"
        cats[c] = cats.get(c, 0) + 1
    if cats:
        print("分类分布: " + " / ".join(f"{k} {v}" for k, v in
                                   sorted(cats.items(), key=lambda kv: -kv[1])))


def cmd_export(args):
    bank = IconBank(args.bank)
    d = bank.export_dict(args.out)
    print(f"已导出 {len(d)} 条 -> {os.path.abspath(args.out)}")
    print("下游加载后可直接用 key/category/labels 做查表，"
          "比对走 IconBank.query 即可。")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="本地自扩增 APP 图标库")
    ap.add_argument("--bank", default="iconbank")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bootstrap", help="从本机已装程序自动播种")
    b.add_argument("--limit", type=int, default=400)
    b.set_defaults(func=cmd_bootstrap)

    ls = sub.add_parser("ls", help="列出库内条目")
    ls.add_argument("--category", default=None, help="只看某个分类")
    ls.add_argument("--name", default=None, help="按名字过滤")
    ls.set_defaults(func=cmd_ls)

    ex = sub.add_parser("export", help="导出查表字典给下游智能体")
    ex.add_argument("--out", default="iconbank_dict.json")
    ex.set_defaults(func=cmd_export)

    pd = sub.add_parser("pending", help="列出待确认图块")
    pd.set_defaults(func=cmd_pending)

    lb = sub.add_parser("label", help="给待确认图块命名入库")
    lb.add_argument("key")
    lb.add_argument("name")
    lb.set_defaults(func=cmd_label)

    ad = sub.add_parser("add", help="用一张图入库")
    ad.add_argument("image")
    ad.add_argument("name")
    ad.add_argument("--tag", default=None, help="标签，逗号分隔，如 618,促销")
    ad.set_defaults(func=cmd_add)

    vp = sub.add_parser("variant", help="给已有名字追加一个视觉变体")
    vp.add_argument("name")
    vp.add_argument("image")
    vp.add_argument("--tag", default=None, help="变体标签，如 618 / 双十一")
    vp.set_defaults(func=cmd_variant)

    bp = sub.add_parser("bench", help="测查询速度")
    bp.add_argument("--repeat", type=int, default=50)
    bp.set_defaults(func=cmd_bench)

    st = sub.add_parser("stats", help="库统计")
    st.set_defaults(func=cmd_stats)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
