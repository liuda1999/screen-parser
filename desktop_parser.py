# -*- coding: utf-8 -*-
"""
desktop_parser.py
纯 CPU 的桌面截图结构化解析器。

输入：一张桌面截图（png/jpg）
输出：
  1) out/desktop.json        —— 区域 + 元素的结构化数据，直接喂给大模型
  2) out/desktop_digest.txt  —— 紧凑的文本摘要（token 友好）
  3) out/desktop_som.png     —— Set-of-Marks 标注图（编号框，给视觉模型看）

依赖：opencv-python-headless, numpy, pillow, rapidocr-onnxruntime
用法：python desktop_parser.py shot.png [-o out]
"""
import argparse
import re
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def load_font(size):
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def imread_unicode(path):
    """
    读图（Windows 中文路径安全）。读不到返回 None。

    不抛 SystemExit：这是库函数，抛 SystemExit 会让调用方的 `except Exception`
    完全抓不到，直接把进程带走。需要中断的场合由上层决定。
    """
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """写图（Windows 中文路径安全）。成功返回 True，与 iconbank.imwrite_u 保持一致。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise SystemExit(f"无法写入图片: {path}")
    buf.tofile(path)
    return True


# ---------------------------------------------------------------- 任务栏检测
def detect_taskbar_top(img):
    """返回任务栏上边界 y，找不到返回 None。利用底部带状区域单色程度高这一先验。"""
    h, _ = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    med = np.median(gray, axis=1, keepdims=True)
    frac = (np.abs(gray - med) <= 8).mean(axis=1)

    y = h - 1
    if frac[y] < 0.88:
        return _edge_fallback(img)
    while y > 0 and frac[y - 1] >= 0.88:
        y -= 1
    band_h = h - y
    if 24 <= band_h <= 150:
        return int(y)
    return _edge_fallback(img)


def _edge_fallback(img):
    """底部 25% 内找最强水平边缘，作为任务栏上边界。"""
    h, _ = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_grad = np.abs(np.diff(g, axis=0)).mean(axis=1)
    lo = int(h * 0.75)
    y = lo + int(np.argmax(row_grad[lo:]))
    if row_grad[y] > 3.0 and 24 <= h - y <= 170:
        return int(y)
    return None


def detect_layout(img, force=None):
    if force in ("phone", "desktop"):
        return force
    """
    判定是手机界面还是桌面。

    竖屏长宽比最稳，但横屏的手机截图（应用详情页、横屏游戏）也真实存在，
    所以再补两个信号：没有任务栏、且顶部有一条极窄的状态栏文字。
    """
    h, w = img.shape[:2]
    if h / max(1, w) >= 1.35:
        return "phone"
    if w / max(1, h) < 1.1:
        return "desktop"

    # 判据不是"底部色带有多花"，而是"能不能切出应用槽位"：
    # 真实任务栏一定有多个图标槽；应用详情页的底部留白切不出来。
    # 用固定占比阈值会踩边界（实测某桌面 busy=0.0394 刚好低于 0.04 就被判成手机）。
    tbt = detect_taskbar_top(img)
    if tbt is not None:
        try:
            if len(taskbar_slots(img, tbt)) >= 2:
                return "desktop"
        except Exception:
            pass

    return "phone"


def detect_cards(img, top=0, bottom=None, min_ratio=0.008, max_ratio=0.55):
    """
    找"卡片/气泡"级的色块：内部平坦、被不同颜色包围、尺度适中的矩形。

    手机界面里聊天气泡、消息卡片、设置分组大多是这种结构，
    靠"局部方差低 + 边缘有反差"就能切出来，不需要模型。
    """
    H, W = img.shape[:2]
    bottom = H if bottom is None else bottom
    if bottom - top < 40:
        return []
    roi = img[top:bottom]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

    k = max(5, (min(roi.shape[:2]) // 40) | 1)
    mean = cv2.blur(gray, (k, k))
    sq = cv2.blur(gray * gray, (k, k))
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    flat = (std < 7.0).astype(np.uint8)

    flat = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(flat, 8)
    area_img = float(roi.shape[0] * roi.shape[1])
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a / area_img < min_ratio or a / area_img > max_ratio:
            continue
        if w < W * 0.15 or h < 16:
            continue
        # 只排除"铺满整块 ROI"的组件（那是页面底色，不是卡片）
        if y <= 1 and y + h >= roi.shape[0] - 2:
            continue
        if x <= 1 and x + w >= W - 2:
            continue
        fill = a / float(w * h)
        if fill < 0.55:
            continue

        inner = roi[y + 2:y + h - 2, x + 2:x + w - 2]
        if inner.size == 0:
            continue
        c_in = np.median(inner.reshape(-1, 3), axis=0)

        # 取"不属于该组件"的像素作为外部色。
        # 不能用 bbox 外扩 4px 的方环——形态学开运算已经把组件收缩过，
        # 那个方环仍然落在卡片内部，内外同色会把所有卡片都判掉。
        pad = max(6, int(0.10 * max(w, h)))
        ry0, ry1 = max(0, y - pad), min(roi.shape[0], y + h + pad)
        rx0, rx1 = max(0, x - pad), min(W, x + w + pad)
        patch = roi[ry0:ry1, rx0:rx1]
        own = (labels[ry0:ry1, rx0:rx1] == i)
        ring = patch[~own]
        if ring.shape[0] < 20:
            continue
        c_out = np.median(ring, axis=0)
        if float(np.abs(c_in.astype(np.int16) - c_out.astype(np.int16)).sum()) < 30:
            continue

        sub = (labels[y:y + h, x:x + w] == i)
        cov = sub.sum(axis=1) / float(max(1, w))
        strong = np.where(cov > 0.55)[0]
        if strong.size >= 4:
            y0 = int(strong.min()); y1 = int(strong.max()) + 1
        else:
            y0, y1 = 0, h
        out.append([int(x), int(y + y0 + top), int(x + w), int(y + y1 + top)])

    # 去掉互相嵌套的，只留外层
    out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in out:
        if all(_iou(b, k2) < 0.35 for k2 in keep):
            keep.append(b)
    return keep[:12]


def taskbar_slots(img, top, exclude_x=None):
    """
    在任务栏带内切分应用图标槽位。

    两路内容证据：与背景的色彩差（亮色图标）+ Canny 边缘（深色图标）。
    仅靠色彩差时，深色图标在深色任务栏上会整块消失，所以必须叠加边缘。
    再用「任务栏图标等间距排布」这一先验，把两路都没看见的槽位补齐。
    """
    h, w = img.shape[:2]
    band = img[top:h]
    if band.size == 0 or band.shape[0] < 8:
        return []

    bg = np.median(band.reshape(-1, 3), axis=0)
    diff = np.abs(band.astype(np.int16) - bg).sum(axis=2)
    edges = cv2.Canny(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), 30, 90)

    col_color = (diff > 45).mean(axis=0)
    col_edge = (edges > 0).mean(axis=0)
    mask = (col_color > 0.12) | (col_edge > 0.04)
    if exclude_x:
        mask[max(0, exclude_x[0]):min(w, exclude_x[1])] = False
    if not mask.any():
        return []

    m = cv2.morphologyEx(mask.astype(np.uint8).reshape(1, -1),
                         cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0]

    runs, x = [], 0
    while x < w:
        if not m[x]:
            x += 1
            continue
        x2 = x
        while x2 + 1 < w and m[x2 + 1]:
            x2 += 1
        runs.append([x, x2 + 1])
        x = x2 + 1

    raw = [r for r in runs if 16 <= r[1] - r[0] <= 140]
    if not raw:
        return []

    boxes = [list(r) for r in raw]
    starts = [r[0] for r in raw]
    pitches = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
    pitches = [p for p in pitches if 30 <= p <= 130]

    centers = [((r[0] + r[1]) / 2.0, True) for r in raw]
    if pitches:
        pitch = int(round(float(np.median(pitches))))
        busy = np.where(m)[0]
        lo, hi = raw[0][0], int(busy.max()) + 1
        if 0 < hi - lo <= pitch * 24:
            x = lo
            while x < hi:
                win = m[x:min(x + pitch, w)]
                cols = np.where(win)[0]
                if cols.size:
                    centers.append((x + float(cols.mean()), True))
                else:
                    centers.append((x + pitch / 2.0, False))
                x += pitch

    # 合并同一槽位的多个中心点，再用任务栏几何先验统一成正方形。
    # 图标大小与竖向位置由任务栏高度决定，不依赖色彩可见范围，
    # 这样深色图标在深色任务栏上也能拿到正确的外框。
    centers.sort(key=lambda c: c[0])
    merged = []
    tol = (pitches[0] if pitches else 40) * 0.45
    for cx, _ in centers:
        if merged and abs(cx - merged[-1]) < tol:
            continue
        merged.append(cx)

    band_h = band.shape[0]
    side = int(max(16, min(round(band_h * 0.667), 64)))
    cy = int(top + band_h / 2.0)

    out = []
    for cx in merged:
        x0 = int(round(cx - side / 2.0))
        x1 = x0 + side
        if x0 < 0 or x1 > w:
            continue
        y0 = max(0, cy - side // 2)
        y1 = min(h, cy + side // 2)
        out.append([x0, y0, x1, y1])
    return out


# ---------------------------------------------------------------- 窗口检测
def _nms(boxes, thr=0.4):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    keep = []
    for b in boxes:
        if all(_iou(b, k) <= thr for k in keep):
            keep.append(b)
    return keep


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter + 1e-6)


def detect_windows(img, taskbar_top):
    """检测窗口级大矩形区域：亮色卡片 + Canny 四边形双路，再做 NMS。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    area_img = float(w * h)
    cands = []

    _, th = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, ww, hh = cv2.boundingRect(c)
        if ww * hh >= 0.10 * area_img:
            cands.append([x, y, x + ww, y + hh])

    edges = cv2.Canny(gray, 40, 120)
    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 0.10 * area_img:
            continue
        p = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(p) != 4:
            continue
        x, y, ww, hh = cv2.boundingRect(p)
        if ww * hh >= 0.12 * area_img:
            cands.append([x, y, x + ww, y + hh])

    # 占满整屏的"窗口"是误判：那通常是整屏界面本身，不是浮动窗口
    cands = [c for c in cands
             if (c[2] - c[0]) * (c[3] - c[1]) <= 0.85 * area_img]

    out = []
    for b in _nms(cands):
        if taskbar_top is not None and b[3] > taskbar_top:
            b = [b[0], b[1], b[2], taskbar_top]
        if b[2] - b[0] > 60 and b[3] - b[1] > 60:
            out.append([int(v) for v in b])
    return out


# ---------------------------------------------------------------- OCR
def run_ocr(img, min_score=0.55, mode="balanced"):
    """文字提取是最高优先级，所以走 ocr_plus 的高召回封装。"""
    from ocr_plus import run_ocr_plus
    items = run_ocr_plus(img, mode=mode, min_score=min(min_score, 0.45))
    return [t for t in items if t["text"]]


# ---------------------------------------------------------------- 桌面图标
def _center_x(b):
    return (b[0] + b[2]) / 2.0


def refine_icon_box(img, label_bbox, search_h=104, win_half=None):
    """在标签正上方搜索一块非背景连通域，作为图标的真实外框。"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = label_bbox
    cx = (x1 + x2) // 2
    half = win_half if win_half else int(max(x2 - x1, 40) * 0.75) + 8
    top = max(0, y1 - search_h)
    left, right = max(0, cx - half), min(W, cx + half)
    patch = img[top:max(top + 1, y1 - 3), left:right]
    if patch.size == 0 or patch.shape[0] < 16:
        return None

    bg = np.median(patch.reshape(-1, 3), axis=0)
    diff = np.abs(patch.astype(np.int16) - bg).sum(axis=2)
    m = (diff > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cx_local = cx - left
    best = None
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, ww, hh = cv2.boundingRect(c)
        if ww < 14 or hh < 14 or ww > 160 or hh > 160:
            continue
        if x + ww < cx_local - half * 0.8 or x > cx_local + half * 0.8:
            continue
        # 贴着搜索窗边缘的轮廓是被裁断的，框出来必然错位，直接丢弃
        if x <= 0 or y <= 0 or x + ww >= m.shape[1] or y + hh >= m.shape[0]:
            continue
        bottom = y + hh
        if best is None or bottom > best[0]:
            best = (bottom, x, y, ww, hh)
    if best is None:
        return None
    _, x, y, ww, hh = best
    size = max(ww, hh)
    ncx = left + x + ww / 2.0
    nby = top + y + hh
    return [int(ncx - size / 2), int(nby - size), int(ncx + size / 2), int(nby)]


BADGE_RE = re.compile(r"^[\d\s+.:\-]{1,7}$")


def badge_like(t):
    """角标特征：纯数字/数字加符号的极短串（99+、12.12、69）。"""
    t = (t or "").strip()
    return bool(t) and bool(BADGE_RE.match(t))


def build_desktop_icons(img, texts, area_top, area_bottom, gap_tol=78,
                        line_tol=10, search_h=104):
    """
    桌面图标的关键先验：文件名标签就贴在图标正下方。
    因此把「像标签的文本」按列聚类，每簇 = 一个图标，再从标签上方视觉定位图标框。
    返回 (icons, 已消费的文本对象列表)
    """
    labels = [t for t in texts
              if t["bbox"][1] >= area_top and t["bbox"][3] <= area_bottom
              and (t["bbox"][2] - t["bbox"][0]) <= 230
              and (t["bbox"][3] - t["bbox"][1]) <= 34]
    if not labels:
        return [], []

    order = sorted(range(len(labels)), key=lambda i: _center_x(labels[i]["bbox"]))
    cols, cur = [], [order[0]]
    for i in order[1:]:
        if _center_x(labels[i]["bbox"]) - _center_x(labels[cur[-1]]["bbox"]) <= gap_tol:
            cur.append(i)
        else:
            cols.append(cur)
            cur = [i]
    cols.append(cur)

    groups = []
    for col in cols:
        col.sort(key=lambda i: labels[i]["bbox"][1])
        merged, buf = [], [col[0]]
        for i in col[1:]:
            prev, now = labels[buf[-1]]["bbox"], labels[i]["bbox"]
            if now[1] - prev[3] <= line_tol and _ov(prev, now) > 0.3:
                buf.append(i)
            else:
                merged.append(buf)
                buf = [i]
        merged.append(buf)
        groups.extend(merged)

    # 列间距决定图标搜索窗大小：图标边长通常约为列间距的 0.6-0.7
    col_cx = []
    for g in groups:
        xs = [(labels[i]["bbox"][0] + labels[i]["bbox"][2]) / 2.0 for i in g]
        col_cx.append(sum(xs) / len(xs))
    col_cx.sort()
    diffs = [col_cx[k + 1] - col_cx[k] for k in range(len(col_cx) - 1)]
    lo = max(28.0, img.shape[1] * 0.06)
    hi = img.shape[1] * 0.40
    diffs = [d for d in diffs if lo <= d <= hi]
    pitch = float(np.median(diffs)) if diffs else 0.0

    icons, consumed = [], []
    for g in groups:
        bs = [labels[i]["bbox"] for i in g]
        x1 = min(b[0] for b in bs); y1 = min(b[1] for b in bs)
        x2 = max(b[2] for b in bs); y2 = max(b[3] for b in bs)
        name = " ".join(labels[i]["text"] for i in g)
        label_box = [int(x1), int(y1), int(x2), int(y2)]

        if pitch >= 40:
            icon_box = refine_icon_box(img, label_box,
                                       search_h=int(pitch * 1.15),
                                       win_half=int(pitch * 0.62))
        else:
            icon_box = refine_icon_box(img, label_box, search_h=search_h)
        if icon_box is None:
            size = 48
            ccx = (x1 + x2) / 2.0
            icon_box = [int(ccx - size / 2), int(y1 - size - 6),
                        int(ccx + size / 2), int(y1 - 6)]
        if icon_box is None:
            size = 48
            cx = (x1 + x2) / 2.0
            icon_box = [int(cx - size / 2), int(y1 - size - 6),
                        int(cx + size / 2), int(y1 - 6)]

        badge = None
        if badge_like(name):
            # 角标不是名字：单独挂到 badge 上，名字留空（宁可空，不能错）
            badge, name = name, None
        icons.append({"name": name, "badge": badge, "label_bbox": label_box,
                      "icon_bbox": icon_box, "_g": list(g)})

    # 滤掉过小的伪图标（多半是搜索框、状态栏里的零碎文字）
    min_side = max(22, int(0.022 * img.shape[1]))
    icons = [ic for ic in icons
             if min(ic["icon_bbox"][2] - ic["icon_bbox"][0],
                    ic["icon_bbox"][3] - ic["icon_bbox"][1]) >= min_side
             and icon_like(img, ic["icon_bbox"])]

    # 去重：同一图标可能被相邻两行标签各推一次，保留框更大的
    icons.sort(key=lambda ic: -((ic["icon_bbox"][2] - ic["icon_bbox"][0]) *
                                (ic["icon_bbox"][3] - ic["icon_bbox"][1])))
    ded = []
    for ic in icons:
        if all(_iou(ic["icon_bbox"], d["icon_bbox"]) < 0.45 for d in ded):
            ded.append(ic)
    ded.sort(key=lambda ic: (ic["icon_bbox"][1], ic["icon_bbox"][0]))
    # 只把"活下来的图标"对应的标签标记为已消费，
    # 否则被形状校验剔除的图标会把它的文字一起吞掉，正文里就凭空少一行。
    consumed = [labels[i] for ic in ded for i in ic.pop("_g", [])]
    return ded, consumed


def _ov(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    return ix / (min(a[2] - a[0], b[2] - b[0]) + 1e-6)


# ---------------------------------------------------------------- 组装
def _crop(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    patch = img[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return patch if patch.size else None


def _match_icon(img, bbox, bank, reinforce=False, keep_pending=False, learn=None):
    """裁出图块 -> 查图标库 -> 可选顺手入库。返回要挂到元素上的字段。

    learn: None 不入库；True 用命中的名字入库；字符串则按该名字入库。
    trim 用默认的双约定取优，兼顾方形图标与深色图标。
    """
    patch = _crop(img, bbox)
    if patch is None:
        return {}
    name, score, key = bank.query(patch)
    out = {"confidence": round(float(score), 3)}
    if name:
        out["name"] = name
        if reinforce:
            bank.reinforce(key, patch)
        if learn:
            bank.remember(patch, learn if isinstance(learn, str) else name,
                          source="scan")
    elif keep_pending:
        pk = bank.add_pending(patch, position=[int(v) for v in bbox])
        if pk:
            out["pending_key"] = pk
    return out


def build(img_path, out_dir="out", gap_tol=78, min_score=0.55, write_files=True,
          bank=None, bank_path=None, reinforce=False, auto_bank=True, learn=True,
          ocr_mode="balanced", force_layout=None):
    t0 = time.time()
    img = imread_unicode(img_path)
    if img is None:
        raise ValueError(f"无法读取图片（文件不存在或已损坏）: {img_path}")
    h, w = img.shape[:2]

    if bank is None and auto_bank and bank_path is None and os.path.isdir("iconbank"):
        bank_path = "iconbank"
    if bank is None and bank_path:
        from iconbank import IconBank
        bank = IconBank(bank_path)

    layout = detect_layout(img, force=force_layout)

    tb_top = detect_taskbar_top(img)
    tb_top = tb_top if tb_top is not None else h
    wins = detect_windows(img, tb_top if tb_top < h else None) if layout == "desktop" else []

    t1 = time.time()
    texts = run_ocr(img, min_score=min_score, mode=ocr_mode)
    t2 = time.time()

    regions, elements = [], []
    eid = [0]

    def add_el(region_id, kind, bbox, **kw):
        eid[0] += 1
        e = {"id": f"E{eid[0]}", "region": region_id, "type": kind,
             "bbox": [int(v) for v in bbox]}
        e.update({k: v for k, v in kw.items() if v is not None})
        elements.append(e)
        return e

    if layout == "phone":
        _assemble_phone(img, texts, regions, add_el, gap_tol)
        t3 = time.time()
        return _finish(img, img_path, regions, elements, texts, t0, t1, t2, t3,
                       out_dir, write_files, bank, layout)

    tb_texts = []
    if tb_top < h:
        tb_texts = [t for t in texts if t["bbox"][1] >= tb_top - 2]
    clock_x = None
    if tb_texts:
        clock_x = [min(t["bbox"][0] for t in tb_texts), w]

    win_regions = []
    unknown = list(texts)
    if tb_texts:
        reg = {"id": "R1", "label": "任务栏", "bbox": [0, int(tb_top), w, h],
               "elements": []}
        regions.append(reg)
        for s in taskbar_slots(img, tb_top, exclude_x=clock_x):
            extra = _match_icon(img, s, bank, reinforce=reinforce,
                                keep_pending=True, learn=learn) if bank else {}
            add_el("R1", "taskbar_app", s, **extra)
        for t in tb_texts:
            add_el("R1", "text", t["bbox"], text=t["text"], score=t["score"])
            unknown.remove(t)
        win_regions.append(reg)

    rid = len(regions) + 1
    for wb in wins:
        inside = [t for t in unknown
                  if t["bbox"][0] >= wb[0] - 4 and t["bbox"][1] >= wb[1] - 4
                  and t["bbox"][2] <= wb[2] + 4 and t["bbox"][3] <= wb[3] + 4]
        title = None
        if inside:
            first = min(t["bbox"][1] for t in inside)
            line1 = [t for t in inside if t["bbox"][1] <= first + 8]
            line1.sort(key=lambda t: t["bbox"][0])
            title = " ".join(t["text"] for t in line1[:3])
        reg = {"id": f"R{rid}", "label": f"窗口 {title or ''}".strip(),
               "bbox": [int(v) for v in wb], "elements": []}
        regions.append(reg)
        for t in inside:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])
            unknown.remove(t)
        rid += 1

    area_top = 0
    area_bottom = tb_top
    for wb in wins:
        if wb[1] < 40:
            area_top = max(area_top, wb[3])

    icons, consumed = build_desktop_icons(img, unknown, area_top, area_bottom, gap_tol=gap_tol)
    for t in consumed:
        if t in unknown:
            unknown.remove(t)
    if icons:
        ub = [min(i["icon_bbox"][0] for i in icons), min(i["icon_bbox"][1] for i in icons),
              max(max(i["icon_bbox"][2], (i["label_bbox"] or i["icon_bbox"])[2]) for i in icons),
              max(max(i["icon_bbox"][3], (i["label_bbox"] or i["icon_bbox"])[3]) for i in icons)]
        reg = {"id": f"R{rid}", "label": "桌面图标区", "bbox": [int(v) for v in ub],
               "elements": []}
        regions.append(reg)
        for ic in icons:
            extra = _match_icon(img, ic["icon_bbox"], bank, reinforce=reinforce,
                                learn=learn) if bank else {}
            mapped = {}
            if extra.get("name"):
                # 桌面图标的 name 来自 OCR 文件名，图标库的结论单独放在 app 里
                mapped = {"app": extra["name"], "app_score": extra["confidence"]}
            elif learn and bank:
                # 没匹配到 App：说明这是文件类型图标，用「分类+后缀」当名字入库，
                # 这样同一个 Excel 图标不会因为文件名不同而反复建条目
                ext = os.path.splitext(ic["name"])[1].lower()
                if ext:
                    from iconbank import guess_category
                    cat = guess_category(ic["name"])
                    patch = _crop(img, ic["icon_bbox"])
                    if patch is not None:
                        bank.remember(patch, f"{cat}{ext}", source="filetype",
                                      kind="file", category=cat,
                                      labels=[ext.lstrip(".")])
            add_el(reg["id"], "desktop_icon", ic["icon_bbox"],
                   name=ic["name"], label_bbox=ic["label_bbox"], **mapped)
        rid += 1

    rest = [t for t in unknown]
    if rest:
        ub = [min(t["bbox"][0] for t in rest), min(t["bbox"][1] for t in rest),
              max(t["bbox"][2] for t in rest), max(t["bbox"][3] for t in rest)]
        reg = {"id": f"R{rid}", "label": "其他文本", "bbox": [int(v) for v in ub],
               "elements": []}
        regions.append(reg)
        for t in rest:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])

    t3 = time.time()
    return _finish(img, img_path, regions, elements, texts, t0, t1, t2, t3,
                   out_dir, write_files, bank, layout)


def icon_like(img, box):
    """
    判断一个框里是不是"图标"而不是"一行文字"或"一整块背景"。

    基准色取框**外面**一圈，而不是框内部边缘——
    图标通常紧贴框，拿内部边缘估背景会把图标自己当成背景。

    判定：内容在框内双向都填满（图标是块，文字行是细长横条）。
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    ph, pw = y2 - y1, x2 - x1
    if min(ph, pw) < 18:
        return False
    if abs(pw - ph) / float(max(pw, ph)) > 0.5:
        return False

    H, W = img.shape[:2]
    pad = max(3, int(0.18 * min(ph, pw)))
    X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
    X2, Y2 = min(W, x2 + pad), min(H, y2 + pad)
    outer = img[Y1:Y2, X1:X2]
    if outer.size == 0:
        return False
    m = np.ones(outer.shape[:2], bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    if m.sum() < 20:
        return False

    bg = np.median(outer[m], axis=0)
    inner = img[y1:y2, x1:x2]
    d = np.abs(inner.astype(np.int16) - bg).sum(axis=2)
    ys, xs = np.where(d > 60)
    if len(xs) < 24:
        return False

    ch = ys.max() - ys.min() + 1
    cw = xs.max() - xs.min() + 1
    if ch < 0.45 * ph or cw < 0.35 * pw:
        return False
    return True


def detect_icon_blobs(img, top=0, bottom=None, min_side=28, min_count=4):
    """
    不依赖文字的图标检测：找"尺寸一致、近方形、彼此成网格"的色块。

    为什么必须有这条路径：iOS 大图标模式、隐藏名称的桌面根本没有文字标签，
    纯标签驱动会一个都认不出来（实测 iPhone 桌面 24 个图标全丢）。
    这里不认名字，只回答"屏幕上有几个图标、各自在哪"。
    """
    H, W = img.shape[:2]
    bottom = H if bottom is None else bottom
    roi = img[top:bottom]
    if roi.size == 0 or roi.shape[0] < 80:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # 图标相对壁纸：要么更"有色彩"，要么边缘更强
    score = np.maximum(sat, grad * 0.25)
    thr = np.percentile(score, 82)
    m = (score > max(thr, 26)).astype(np.uint8) | (val > 235).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w < min_side or h < min_side:
            continue
        if not (0.68 <= w / float(h) <= 1.45):
            continue
        if a / float(w * h) < 0.62:
            continue
        if w > W * 0.35 or h > (bottom - top) * 0.35:
            continue
        cands.append([int(x), int(y + top), int(x + w), int(y + h + top)])

    if len(cands) < min_count:
        return []

    # 尺寸一致性：真实图标网格的边长高度一致，按边长聚类取最大的一簇
    sides = np.array([((b[2] - b[0]) + (b[3] - b[1])) / 2.0 for b in cands])
    order = np.argsort(sides)
    groups, cur = [], [order[0]]
    for k in order[1:]:
        if sides[k] - sides[cur[-1]] <= max(4.0, sides[cur[-1]] * 0.18):
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    best = max(groups, key=len)
    if len(best) < min_count:
        return []
    keep = [cands[k] for k in best]

    keep.sort(key=lambda b: (b[1], b[0]))
    ded = []
    for b in keep:
        if all(_iou(b, d) < 0.45 for d in ded):
            ded.append(b)
    if len(ded) < 4:
        return ded

    # 网格反推：图标必然成行列排布。用候选中心估出列距/行距，
    # 再按格子重建外框——既能补齐漏检的格子，也能把尺寸统一到真实边长。
    def _cluster(vals, tol):
        vals = sorted(vals)
        out = [vals[0]]
        for v in vals[1:]:
            if v - out[-1] > tol:
                out.append(v)
        return out

    side = float(np.median([min(b[2] - b[0], b[3] - b[1]) for b in ded]))
    cxs = _cluster([(b[0] + b[2]) / 2.0 for b in ded], max(12.0, side * 0.55))
    cys = _cluster([(b[1] + b[3]) / 2.0 for b in ded], max(12.0, side * 0.55))
    if len(cxs) < 3 or len(cys) < 3:
        return ded

    cell_x = float(np.median([cxs[k + 1] - cxs[k] for k in range(len(cxs) - 1)]))
    cell_y = float(np.median([cys[k + 1] - cys[k] for k in range(len(cys) - 1)]))
    if cell_x < side * 0.9 or cell_y < side * 0.9:
        return ded

    icon_side = int(round(min(cell_x, cell_y) * 0.72))
    grid = []
    for cy in cys:
        for cx in cxs:
            b = [int(cx - icon_side / 2), int(cy - icon_side / 2),
                 int(cx + icon_side / 2), int(cy + icon_side / 2)]
            if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > bottom:
                continue
            patch = img[b[1]:b[3], b[0]:b[2]]
            if patch.size == 0:
                continue
            ps = patch.reshape(-1, 3).astype(np.int16)
            if float(ps.std(axis=0).mean()) < 12.0:
                continue          # 格子是纯色背景，说明这里没有图标
            grid.append(b)
    return grid if len(grid) >= len(ded) else ded


def _grid_meta(icons):
    """从图标框推出行列结构：几列几行、行列间距。下游按格子定位比按散点更快。"""
    if not icons:
        return {}
    cxs = sorted((i["icon_bbox"][0] + i["icon_bbox"][2]) / 2.0 for i in icons)
    cys = sorted((i["icon_bbox"][1] + i["icon_bbox"][3]) / 2.0 for i in icons)
    xs, ys = [cxs[0]], [cys[0]]
    for v in cxs[1:]:
        if v - xs[-1] > 10:
            xs.append(v)
    for v in cys[1:]:
        if v - ys[-1] > 10:
            ys.append(v)
    cols = len(xs)
    rows = len(ys)
    px = int(round((xs[-1] - xs[0]) / (cols - 1))) if cols > 1 else 0
    py = int(round((ys[-1] - ys[0]) / (rows - 1))) if rows > 1 else 0
    return {"cols": cols, "rows": rows, "pitch_x": px, "pitch_y": py}


def color_name(bgr):
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, sat, val = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if val < 60:
        return "黑"
    if sat < 45:
        return "白" if val > 190 else "灰"
    if h < 12 or h >= 168:
        return "红"
    if h < 22:
        return "橙"
    if h < 34:
        return "黄"
    if h < 78:
        return "绿"
    if h < 100:
        return "青"
    if h < 130:
        return "蓝"
    return "紫"


def detect_buttons(img, top=0, bottom=None, min_ratio=0.0012, max_ratio=0.035):
    """
    找"实心彩色按钮"：高饱和 + 内部均匀 + 近圆/近方圆。

    通话界面里的红色挂断、绿色接听就是典型。这类元素对智能体比文字更重要，
    只读文字等于不知道可以点哪里。
    """
    H, W = img.shape[:2]
    bottom = H if bottom is None else bottom
    roi = img[top:bottom]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    m = ((sat > 95) & (val > 85)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    area_img = float(W * (bottom - top))
    out = []
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        if a / area_img < min_ratio or a / area_img > max_ratio:
            continue
        if not (0.62 <= w_ / float(h_) <= 1.60):
            continue
        if w_ < 0.035 * W or h_ < 0.02 * (bottom - top):
            continue
        fill = a / float(w_ * h_)
        if fill < 0.62:
            continue
        r = min(w_, h_) / 2.0
        circ = a / max(1.0, np.pi * r * r)
        if circ < 0.55:
            continue
        inner = roi[y + 2:y + h_ - 2, x + 2:x + w_ - 2]
        if inner.size == 0:
            continue
        mean = inner.reshape(-1, 3).mean(axis=0)
        # 按钮中间常有一个白色图标，方差天然偏大，所以不放太严；
        # 真正的区分靠"是否落在卡片里"（见调用处）
        std = float(inner.reshape(-1, 3).std())
        if std > 110:
            continue
        out.append({"bbox": [int(x), int(y + top), int(x + w_), int(y + h_ + top)],
                    "color": color_name(mean),
                    "rgb": [int(v) for v in mean[::-1]]})
    out.sort(key=lambda b: -((b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1])))
    keep = []
    for b in out:
        if all(_iou(b["bbox"], k["bbox"]) < 0.4 for k in keep):
            keep.append(b)
    return keep[:8]


def collect_panels(img, top, bottom):
    """
    合并"亮度差面板"与"内部平坦卡片"两路候选，去重后返回。

    两路各有盲区：通知条内部有模糊配图（不平坦），聊天气泡与底色差异小。
    同时用才不漏，但必须去重——否则同一块区域会出两个"卡片"区。
    """
    cands = list(detect_panels(img, top, bottom))
    for cb in detect_cards(img, top, bottom):
        if all(_iou(cb, p) < 0.35 for p in cands):
            cands.append(cb)
    cands.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in cands:
        if all(_iou(b, k) < 0.35 for k in keep):
            keep.append(b)
    return keep[:6]


def detect_panels(img, top=0, bottom=None):
    """
    找"面板/卡片"：与页面底色亮度差明显的大块矩形。

    聊天气泡、通知卡片内部常有模糊配图，靠"内部平坦"根本切不出来，
    但它们的整体亮度与页面底色差别很大——用这一点抓。
    """
    H, W = img.shape[:2]
    bottom = H if bottom is None else bottom
    roi = img[top:bottom]
    if roi.size == 0 or roi.shape[0] < 40:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.int16)

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border))
    m = (np.abs(gray - bg) > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    area_roi = float(roi.shape[0] * roi.shape[1])
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a / area_roi < 0.03 or a / area_roi > 0.80:
            continue
        if w < W * 0.30 or h < (bottom - top) * 0.06:
            continue
        if not (0.12 <= h / float(w) <= 4.0):
            continue
        if a / float(w * h) < 0.70:
            continue
        # 只排除"铺满整块 ROI"的组件（那是页面底色，不是卡片）
        if y <= 1 and y + h >= roi.shape[0] - 2:
            continue
        if x <= 1 and x + w >= W - 2:
            continue
        sub = (labels[y:y + h, x:x + w] == i)
        cov = sub.sum(axis=1) / float(max(1, w))
        strong = np.where(cov > 0.55)[0]
        if strong.size >= 4:
            y0 = int(strong.min()); y1 = int(strong.max()) + 1
        else:
            y0, y1 = 0, h
        out.append([int(x), int(y + y0 + top), int(x + w), int(y + y1 + top)])
    out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in out:
        if all(_iou(b, k) < 0.4 for k in keep):
            keep.append(b)
    return keep[:6]


def _join_line_titles(rows, texts, w):
    """
    同一行里被检测器切成两半的标题，拼回完整一句。

    例："指纹、" + "面部与密码" 本是同一个设置项，
    只取最左一个会得到残缺标题，违反"文字不能出错"。
    """
    for r in rows:
        tb = r.get("title_bbox")
        if not tb:
            continue
        cy = (tb[1] + tb[3]) / 2.0
        hh = max(8, tb[3] - tb[1])
        same = []
        for t in texts:
            b = t["bbox"]
            if t["text"] == r["title"]:
                continue
            if abs((b[1] + b[3]) / 2.0 - cy) > 0.45 * hh:
                continue
            if b[0] < tb[0] - 4:
                continue
            if b[0] > tb[2] + hh * 3:
                continue
            if b[2] - b[0] > 0.6 * w:
                continue
            same.append(t)
        if not same:
            continue
        parts = [(tb[0], r["title"])] + [(t["bbox"][0], t["text"]) for t in same]
        parts.sort(key=lambda p: p[0])
        merged = "".join(p[1] for p in parts)
        if len(merged) > len(r["title"]):
            r["title"] = merged
            r["title_bbox"] = [min(tb[0], min(t["bbox"][0] for t in same)),
                               min(tb[1], min(t["bbox"][1] for t in same)),
                               max(tb[2], max(t["bbox"][2] for t in same)),
                               max(tb[3], max(t["bbox"][3] for t in same))]
            r["bbox"] = [min(r["bbox"][0], r["title_bbox"][0]),
                         min(r["bbox"][1], r["title_bbox"][1]),
                         max(r["bbox"][2], r["title_bbox"][2]),
                         max(r["bbox"][3], r["title_bbox"][3])]
    return rows


def _rows_from_text_column(texts, w, h):
    """
    从"左对齐的一列标题"反推列表行，不依赖图标是否被检出。

    设置类页面即使左侧图标没识别出来，标题文字仍然齐整地排成一列，
    这一列本身就是最强的列表证据。
    """
    cand = [t for t in texts
            if 0.05 * w <= (t["bbox"][2] - t["bbox"][0]) <= 0.62 * w
            and (t["bbox"][3] - t["bbox"][1]) <= 0.052 * h]
    if len(cand) < 4:
        return [], set()

    cand.sort(key=lambda t: t["bbox"][0])
    tol = max(10.0, 0.035 * w)
    clusters, cur = [], [cand[0]]
    for t in cand[1:]:
        if t["bbox"][0] - cur[-1]["bbox"][0] <= tol:
            cur.append(t)
        else:
            clusters.append(cur)
            cur = [t]
    clusters.append(cur)
    col = max(clusters, key=len)
    if len(col) < 4:
        return [], set()
    # 列表的标题只占一列；桌面图标是 4-5 列齐排，
    # 最大簇占比上不去——这条把"网格"和"列表"分开，避免首页被切成一列 9 行。
    if len(col) < 0.6 * len(cand):
        return [], set()

    col.sort(key=lambda t: t["bbox"][1])
    gaps = [col[k + 1]["bbox"][1] - col[k]["bbox"][1] for k in range(len(col) - 1)]
    if not gaps:
        return [], set()
    med = float(np.median(gaps))
    if med <= 0 or float(np.std(gaps)) / med > 0.65:
        return [], set()

    rows = []
    for t in col:
        tb = t["bbox"]
        rows.append({"icon": None, "title": t["text"], "title_bbox": tb,
                     "bbox": list(tb), "y": (tb[1] + tb[3]) / 2.0})
    return rows, {id(t) for t in col}


def _fill_row_icons(img, rows, w):
    """
    给缺图标的行补上图标：在标题左侧一条竖带里找色块。

    列表里图标和标题是左右关系，通用的"标签上方找图标"根本不适用，
    所以这里按行定位，只在该行左侧那一小块里搜。
    """
    miss = [r for r in rows if not r.get("icon")]
    if not miss:
        return rows
    txs = [r["title_bbox"][0] for r in rows if r.get("title_bbox")]
    if not txs:
        return rows
    title_x = int(np.median(txs))
    strip_l = max(0, int(title_x - 0.085 * w * 2.2))
    strip_r = max(1, title_x - 6)

    for r in miss:
        tb = r["title_bbox"]
        hh = max(10, tb[3] - tb[1])
        y0 = max(0, int(tb[1] - hh * 0.45))
        y1 = min(img.shape[0], int(tb[3] + hh * 0.45))
        if strip_r - strip_l < 12 or y1 - y0 < 12:
            continue
        sub = img[y0:y1, strip_l:strip_r]
        g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        m = (cv2.magnitude(gx, gy) > 40).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        best = None
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, ww, hh2 = cv2.boundingRect(c)
            if ww < 14 or hh2 < 14:
                continue
            if not (0.55 <= ww / float(hh2) <= 1.8):
                continue
            if best is None or ww * hh2 > best[2] * best[3]:
                best = (x, y, ww, hh2)
        if best is None:
            continue
        x, y, ww, hh2 = best
        r["icon"] = [int(strip_l + x), int(y0 + y),
                     int(strip_l + x + ww), int(y0 + y + hh2)]
        r["bbox"] = [int(min(r["bbox"][0], r["icon"][0])),
                     int(min(r["bbox"][1], r["icon"][1])),
                     int(max(r["bbox"][2], r["icon"][2])),
                     int(max(r["bbox"][3], r["icon"][3]))]
    return rows


def _list_groups(rows):
    """按行间距把列表切成卡片组：间距明显变大处断组。"""
    if len(rows) < 3:
        return []
    gaps = [rows[k + 1]["y"] - rows[k]["y"] for k in range(len(rows) - 1)]
    med = float(np.median(gaps))
    if med <= 0:
        return []
    groups, cur = [], [0]
    for k, g in enumerate(gaps):
        if g > med * 1.55:
            groups.append(cur)
            cur = [k + 1]
        else:
            cur.append(k + 1)
    groups.append(cur)
    out = []
    for gi, idxs in enumerate(groups, 1):
        bs = [rows[i]["bbox"] for i in idxs]
        out.append({"index": gi,
                    "bbox": [min(b[0] for b in bs), min(b[1] for b in bs),
                             max(b[2] for b in bs), max(b[3] for b in bs)],
                    "rows": [rows[i]["title"] for i in idxs]})
    return out


def _single_column(icons):
    """单列判定用"最大簇占比"，不用极差——一个离群图标不该否掉整列。"""
    if len(icons) < 3:
        return False
    xs = sorted((i["icon_bbox"][0] + i["icon_bbox"][2]) / 2.0 for i in icons)
    tol = max(14.0, 0.45 * float(np.median(
        [(i["icon_bbox"][2] - i["icon_bbox"][0]) for i in icons])))
    clusters, cur = [], [xs[0]]
    for v in xs[1:]:
        if v - cur[-1] <= tol:
            cur.append(v)
        else:
            clusters.append(cur)
            cur = [v]
    clusters.append(cur)
    return max(len(c) for c in clusters) >= max(3, int(0.6 * len(icons)))


def _build_list_rows(icons, texts, w, h):
    """
    把「左图标 + 右标题」绑成一行。

    iOS 设置、安卓设置、聊天列表都是这种横排结构，
    与桌面"图标在上、名字在下"完全相反。绑不上就是一堆无名框 + 一堆散字。
    """
    rows, used = [], set()

    for ic in icons:
        b = ic["icon_bbox"]
        cy = (b[1] + b[3]) / 2.0
        ih = max(8, b[3] - b[1])
        cands = []
        for t in texts:
            if id(t) in used:
                continue
            tb = t["bbox"]
            if tb[0] < b[2] - 3:
                continue
            if abs((tb[1] + tb[3]) / 2.0 - cy) > 0.62 * ih:
                continue
            if tb[2] - tb[0] > 0.85 * w:
                continue
            cands.append(t)
        if not cands:
            continue
        cands.sort(key=lambda t: t["bbox"][0])
        title = cands[0]
        used.add(id(title))
        ub = [b[0], min(b[1], title["bbox"][1]),
              max(b[2], title["bbox"][2]), max(b[3], title["bbox"][3])]
        rows.append({"icon": b, "title": title["text"],
                     "title_bbox": title["bbox"], "bbox": ub, "y": cy})

    # 有标题但左侧图标没检出来的行，按标题列左对齐补齐，保证名字一个不漏
    if rows:
        txs = sorted(r["title_bbox"][0] for r in rows)
        col = txs[len(txs) // 2]
        for t in texts:
            if id(t) in used:
                continue
            tb = t["bbox"]
            if abs(tb[0] - col) > max(26, 0.04 * w):
                continue
            if tb[2] - tb[0] > 0.85 * w:
                continue
            if tb[3] - tb[1] > 0.055 * h:
                continue
            ty = (tb[1] + tb[3]) / 2.0
            if any(abs(ty - r["y"]) < max(18, 0.012 * h) for r in rows):
                continue
            rows.append({"icon": None, "title": t["text"], "title_bbox": tb,
                         "bbox": tb, "y": ty})
            used.add(id(t))

    rows.sort(key=lambda r: r["y"])
    return rows, used


def _assemble_phone(img, texts, regions, add_el, gap_tol=78):
    """
    手机竖屏布局：状态栏 / 图标网格 / 卡片 / 正文 / 底部栏。

    与桌面的关键差别：手机是「整屏一个应用」，没有浮动窗口，
    所以不能套用桌面那套窗口检测，否则整屏会被吞成一个区域。
    """
    h, w = img.shape[:2]

    # 带区按**行聚类**切，不用固定比例——375px 高的截图里 5.5% 只有 20px，
    # 固定比例会把状态栏和标题栏黏在一起。
    def _cy(t):
        return (t["bbox"][1] + t["bbox"][3]) / 2.0

    lines = []
    if texts:
        ordered = sorted(texts, key=_cy)
        med_h = float(np.median([t["bbox"][3] - t["bbox"][1] for t in texts]) or 10)
        cur = [ordered[0]]
        for t in ordered[1:]:
            if _cy(t) - _cy(cur[-1]) <= max(4.0, 0.55 * med_h):
                cur.append(t)
            else:
                lines.append(cur)
                cur = [t]
        lines.append(cur)
    else:
        med_h = 10.0

    status, nav, bottom = [], [], []
    body_lines = lines
    if lines and _cy(lines[0][0]) < h * 0.14:
        status = lines[0]
        body_lines = lines[1:]
    if body_lines and _cy(body_lines[0][0]) < h * 0.12:
        lh = max(t["bbox"][3] - t["bbox"][1] for t in body_lines[0])
        # 只跟"顶部那条状态栏字号"比和绝对下限比，不跟全图中位字号比——
        # 设置页正文与标题同号，用中位数会把标题判掉。
        base_h = max([t["bbox"][3] - t["bbox"][1] for t in status], default=0) or med_h
        if len(body_lines[0]) <= 2 and lh >= max(0.018 * h, base_h * 0.85):
            nav = body_lines[0]
            body_lines = body_lines[1:]
    if len(body_lines) >= 2:
        last = body_lines[-1]
        if len(last) >= 2 and _cy(last[0]) > h * 0.90:
            same_row = len({round(t["bbox"][1] / max(6, h * 0.01)) for t in last}) <= 2
            if same_row:
                bottom = last
                body_lines = body_lines[:-1]

    body = [t for ln in body_lines for t in ln]
    status_set = set(map(id, status))
    nav_set = set(map(id, nav))
    bot_set = set(map(id, bottom))

    sb_y1 = (min(int(h * 0.15), max(t["bbox"][3] for t in status) + int(h * 0.012))
             if status else int(h * 0.045))
    nav_y0 = (max(0, min(t["bbox"][1] for t in nav) - int(h * 0.008))
              if nav else sb_y1)
    nav_y1 = (min(int(h * 0.30), max(t["bbox"][3] for t in nav) + int(h * 0.012))
              if nav else sb_y1)
    nav_y1 = max(nav_y1, nav_y0 + 10)
    bot_y0 = (max(0, min(t["bbox"][1] for t in bottom) - int(h * 0.010))
              if bottom else int(h * 0.955))
    if bot_y0 <= nav_y1:
        bot_y0 = max(nav_y1 + 1, int(h * 0.955))
    body_top, body_bot = nav_y1, bot_y0

    rid = 1
    if status:
        reg = {"id": f"R{rid}", "label": "状态栏",
               "bbox": [0, 0, w, int(sb_y1)], "elements": []}
        regions.append(reg)
        for t in status:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])
        rid += 1

    if nav:
        nx1 = min(t["bbox"][0] for t in nav)
        nx2 = max(t["bbox"][2] for t in nav)
        reg = {"id": f"R{rid}", "label": "标题栏",
               "bbox": [int(nx1), int(nav_y0), int(nx2), int(nav_y1)], "elements": []}
        regions.append(reg)
        for t in nav:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])
        rid += 1

    icons, consumed = build_desktop_icons(
        img, body, body_top, body_bot,
        gap_tol=max(gap_tol, w // 8), search_h=int(h * 0.075))
    rest = [t for t in body if t not in consumed]

    # 兜底：标签极少但画面满是图标（iOS 大图标模式、隐藏名称的桌面），
    # 纯标签驱动会全军覆没，改用色块网格定位，能认出的名字顺带保留。
    blobs = detect_icon_blobs(img, body_top, body_bot)
    if len(blobs) >= 6 and len(icons) < max(5, int(0.5 * len(blobs))):
        tagged = []
        for b in blobs:
            nm = next((i["name"] for i in icons
                       if _iou(b, i["icon_bbox"]) > 0.30), None)
            tagged.append({"icon_bbox": b, "label_bbox": None, "name": nm})
        icons = tagged

    # 先判是不是"列表"（单列图标 + 右侧有标题）；是就按行组织，不走图标网格
    rows, row_used = ([], set())
    # 路径一：从标题列反推（不依赖图标检测），再用左侧竖带补图标
    trows, tused = _rows_from_text_column(body, w, h)
    if len(trows) >= 4:
        trows = _fill_row_icons(img, trows, w)
        with_icon = sum(1 for r in trows if r.get("icon"))
        # 没有左侧图标的多半是聊天气泡，不是列表
        if with_icon >= max(3, int(0.55 * len(trows))):
            rows, row_used = trows, tused

    # 路径二：已检出图的单列图标
    if not rows and icons and _single_column(icons):
        rows, row_used = _build_list_rows(icons, body, w, h)

    if len(rows) >= 4:
        rows = _join_line_titles(rows, body, w)
        rows = _fill_row_icons(img, rows, w)
        ub = [min(r["bbox"][0] for r in rows), min(r["bbox"][1] for r in rows),
              max(r["bbox"][2] for r in rows), max(r["bbox"][3] for r in rows)]
        reg = {"id": f"R{rid}", "label": "列表", "bbox": [int(v) for v in ub],
               "elements": [], "rows": len(rows), "groups": _list_groups(rows)}
        regions.append(reg)
        for r in rows:
            add_el(reg["id"], "list_row", r["bbox"],
                   name=r["title"], icon_bbox=r["icon"],
                   title_bbox=r["title_bbox"])
        rid += 1
        icons = []
        rest = [t for t in rest if id(t) not in row_used]

    if icons:
        ub = [min(i["icon_bbox"][0] for i in icons), min(i["icon_bbox"][1] for i in icons),
              max(max(i["icon_bbox"][2], (i["label_bbox"] or i["icon_bbox"])[2]) for i in icons),
              max(max(i["icon_bbox"][3], (i["label_bbox"] or i["icon_bbox"])[3]) for i in icons)]
        reg = {"id": f"R{rid}", "label": "图标网格",
               "bbox": [int(v) for v in ub], "elements": [],
               "grid": _grid_meta(icons)}
        regions.append(reg)
        for ic in icons:
            el = add_el(reg["id"], "app_icon", ic["icon_bbox"], name=ic["name"],
                        badge=ic.get("badge"))
            # 未命名的图标也要显式给 null，保证下游拿到稳定 schema
            el.setdefault("name", None)
            el.setdefault("badge", None)
        rid += 1

    taken = list(icons) if icons else []
    if bottom:
        reg = {"id": f"R{rid}", "label": "底部栏",
               "bbox": [0, int(bot_y0), w, h], "elements": []}
        regions.append(reg)
        for t in bottom:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])
        rid += 1

    _has_grid = any(r["label"] in ("列表", "图标网格") for r in regions)
    # 首页/设置页的彩色图标也是成排的实心色块，会和按钮混淆，
    # 所以只在"没有网格/列表"的页面上做按钮检测。
    all_btns = [] if _has_grid else detect_buttons(img, body_top, body_bot)

    def _inside(box, outer):
        return (box[0] >= outer[0] - 4 and box[1] >= outer[1] - 4
                and box[2] <= outer[2] + 4 and box[3] <= outer[3] + 4)

    for pb in ([] if _has_grid else collect_panels(img, body_top, body_bot)):
        inside = [t for t in rest if _inside(t["bbox"], pb)]
        btns = [b for b in all_btns if _inside(b["bbox"], pb)]
        if not inside and not btns:
            continue
        reg = {"id": f"R{rid}", "label": "卡片", "bbox": pb, "elements": []}
        regions.append(reg)
        for t in inside:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])
            rest.remove(t)
        for b in btns:
            add_el(reg["id"], "button", b["bbox"], color=b["color"],
                   rgb=b["rgb"], role="可点击")
            all_btns.remove(b)
        rid += 1

    # 按钮必须"成排"：至少 2 个、尺寸相近、纵向中心落在同一条带里。
    # 设置页的彩色图标是竖排的，靠这条把它们排除掉。
    if len(all_btns) >= 2:
        cys = sorted((b["bbox"][1] + b["bbox"][3]) / 2.0 for b in all_btns)
        med_cy = cys[len(cys) // 2]
        row = [b for b in all_btns
               if abs((b["bbox"][1] + b["bbox"][3]) / 2.0 - med_cy) <= 0.03 * h]
        all_btns = row if len(row) >= 2 else []
    else:
        all_btns = []

    if all_btns:
        ub = [min(b["bbox"][0] for b in all_btns), min(b["bbox"][1] for b in all_btns),
              max(b["bbox"][2] for b in all_btns), max(b["bbox"][3] for b in all_btns)]
        reg = {"id": f"R{rid}", "label": "按钮", "bbox": [int(v) for v in ub],
               "elements": []}
        regions.append(reg)
        for b in all_btns:
            add_el(reg["id"], "button", b["bbox"], color=b["color"],
                   rgb=b["rgb"], role="可点击")
        rid += 1

    if rest:
        ub = [min(t["bbox"][0] for t in rest), min(t["bbox"][1] for t in rest),
              max(t["bbox"][2] for t in rest), max(t["bbox"][3] for t in rest)]

        # 图文块：文字上方紧贴一个大图标 → "应用信息/详情"结构。
        # 这类页面的 App 标识只有图形没有名字，不单独收进来就会整个丢失。
        app_icons = []
        for t in rest[:2]:
            tb = t["bbox"]
            th = max(10, tb[3] - tb[1])
            b = refine_icon_box(img, tb, search_h=int(th * 5.0),
                                win_half=int(0.22 * w))
            if b is None:
                continue
            if (b[3] - b[1]) < 0.10 * h or (b[2] - b[0]) < 0.10 * w:
                continue
            if all(_iou(b, x) < 0.3 for x in app_icons):
                app_icons.append(b)

        is_appinfo = bool(app_icons) or any(
            t["text"].lower().startswith("version") for t in rest)
        reg = {"id": f"R{rid}", "label": "应用信息" if is_appinfo else "正文文本",
               "bbox": [int(v) for v in ub], "elements": []}
        regions.append(reg)
        for b in app_icons:
            el = add_el(reg["id"], "app_icon", b)
            el.setdefault("name", None)
            el.setdefault("badge", None)
            ub = [min(ub[0], b[0]), min(ub[1], b[1]),
                  max(ub[2], b[2]), max(ub[3], b[3])]
        reg["bbox"] = [int(v) for v in ub]
        for t in rest:
            add_el(reg["id"], "text", t["bbox"], text=t["text"], score=t["score"])


def _finish(img, img_path, regions, elements, texts, t0, t1, t2, t3,
            out_dir, write_files, bank, layout):
    h, w = img.shape[:2]
    for r in regions:
        r["elements"] = [e["id"] for e in elements if e["region"] == r["id"]]

    import datetime as _dt
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        src_m = _dt.datetime.fromtimestamp(
            os.path.getmtime(img_path)).astimezone().isoformat(timespec="seconds")
    except OSError:
        src_m = None

    doc = {
        "image": {"path": os.path.abspath(img_path), "width": w, "height": h,
                  "captured_at": src_m, "extracted_at": now},
        "stats": {
            "layout": layout,
            "extracted_at": now,
            "regions": len(regions),
            "elements": len(elements),
            "ocr_texts": len(texts),
            "timing_ms": {"detect": int((t1 - t0) * 1000),
                          "ocr": int((t2 - t1) * 1000),
                          "assemble": int((t3 - t2) * 1000),
                          "total": int((t3 - t0) * 1000)},
        },
        "regions": regions,
        "elements": elements,
    }
    if bank is not None:
        doc["stats"]["iconbank"] = bank.stats()
        doc["stats"]["icon_recognized"] = sum(
            1 for e in elements
            if (e["type"] == "taskbar_app" and e.get("name"))
            or (e["type"] == "desktop_icon" and e.get("app")))

    if write_files:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "desktop.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        with open(os.path.join(out_dir, "desktop_digest.txt"), "w", encoding="utf-8") as f:
            f.write(to_digest(doc))
        draw_som(img, doc, os.path.join(out_dir, "desktop_som.png"))
    return doc


def parse(img_path, gap_tol=78, min_score=0.55):
    """供其他项目直接 import 的入口：只返回结构化结果，不落盘。

    >>> from desktop_parser import parse, to_digest
    >>> doc = parse("shot.png")
    >>> print(to_digest(doc))
    """
    return build(img_path, gap_tol=gap_tol, min_score=min_score, write_files=False)


TYPE_NAME = {
    "button": "按钮",
    "list_row": "列表项",
    "desktop_icon": "桌面图标",
    "taskbar_app": "任务栏应用",
    "app_icon": "App图标",
    "text": "文本",
}


def to_digest(doc):
    L = [f"屏幕 {doc['image']['width']}x{doc['image']['height']}，"
         f"共 {doc['stats']['regions']} 个区域 / {doc['stats']['elements']} 个元素。", ""]
    for r in doc["regions"]:
        b = r["bbox"]
        L.append(f"[{r['id']}] {r['label']}  bbox=({b[0]},{b[1]})-({b[2]},{b[3]})  "
                 f"元素 {len(r['elements'])} 个")
        for g in r.get("groups", []):
            L.append(f"   分组{g['index']}: " + " / ".join(g["rows"]))
        for e in doc["elements"]:
            if e["region"] != r["id"]:
                continue
            eb = e["bbox"]
            tag = TYPE_NAME.get(e["type"], e["type"])
            extra = ""
            if e.get("text"):
                extra = f' "{e["text"]}"'
            elif e.get("name"):
                extra = f' "{e["name"]}"'
            if e.get("app"):
                extra += f' [app={e["app"]}'
                if e.get("app_score") is not None:
                    extra += f' {e["app_score"]:.2f}'
                extra += "]"
            if e.get("badge"):
                extra += f" badge={e['badge']}"
            if e.get("color"):
                extra += f' ({e["color"]})'
                if e.get("role"):
                    extra += f' role={e["role"]}'
            conf = e.get("confidence")
            if conf is not None:
                if e.get("name"):
                    extra += f" conf={conf:.2f}"
                else:
                    extra += f" (未识别 conf={conf:.2f})"
            L.append(f"   {e['id']} {tag}{extra} "
                     f"({eb[0]},{eb[1]})-({eb[2]},{eb[3]})")
            if e.get("icon_bbox"):
                ib = e["icon_bbox"]
                L[-1] += f"  icon=({ib[0]},{ib[1]})-({ib[2]},{ib[3]})"
        L.append("")
    return "\n".join(L)


REGION_COLORS = [
    (86, 156, 214), (120, 200, 140), (240, 180, 90),
    (200, 130, 220), (110, 200, 210), (230, 140, 140),
]


def draw_som(img, doc, path):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil, "RGBA")
    f_num = load_font(12)
    f_tag = load_font(13)

    for i, r in enumerate(doc["regions"]):
        c = REGION_COLORS[i % len(REGION_COLORS)]
        d.rectangle(r["bbox"], outline=c + (255,), width=2)

    for i, r in enumerate(doc["regions"]):
        c = REGION_COLORS[i % len(REGION_COLORS)]
        x, y = r["bbox"][0] + 4, max(0, r["bbox"][1] - 20)
        tw = d.textlength(r["id"], font=f_tag) + 8
        d.rectangle([x, y, x + tw, y + 18], fill=c + (235,))
        d.text((x + 4, y + 2), r["id"], font=f_tag, fill=(255, 255, 255))

    for e in doc["elements"]:
        b = e["bbox"]
        if e["type"] in ("desktop_icon", "app_icon"):
            d.rectangle(b, outline=(255, 210, 90, 255), width=2)
        elif e["type"] == "taskbar_app":
            d.rectangle(b, outline=(120, 220, 255, 255), width=2)
        else:
            d.rectangle(b, outline=(150, 255, 170, 200), width=1)

    for e in doc["elements"]:
        b = e["bbox"]
        if e["type"] == "text":
            continue
        txt = e["id"][1:]
        tw = d.textlength(txt, font=f_num) + 8
        bx = min(max(2, b[0]), pil.width - tw - 2)
        by = max(2, b[1] - 17)
        d.rectangle([bx, by, bx + tw, by + 15], fill=(20, 20, 20, 235))
        d.text((bx + 4, by + 1), txt, font=f_num, fill=(255, 255, 255))

        label = e.get("name") or e.get("app")
        if label and e["type"] in ("taskbar_app", "desktop_icon", "app_icon", "list_row"):
            lw = d.textlength(label, font=f_num) + 8
            if e["type"] == "list_row" and b[2] + lw + 10 < pil.width:
                # 列表行把名字放在行框右侧，避免贴在上一行图标下面造成错读
                lx = b[2] + 8
                ly = (b[1] + b[3]) // 2 - 7
            else:
                lx = min(max(0, (b[0] + b[2]) // 2 - lw // 2), pil.width - lw)
                ly = by - 16
                if ly < 2:
                    ly = min(b[3] + 2, pil.height - 16)
            d.rectangle([lx, ly, lx + lw, ly + 15], fill=(20, 20, 20, 200))
            d.text((lx + 4, ly + 1), label, font=f_num, fill=(120, 235, 160))

    pil.save(path)


def main():
    ap = argparse.ArgumentParser(description="纯 CPU 桌面截图结构化解析")
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--gap", type=int, default=78,
                    help="桌面图标列聚类容差(px)。列距大的桌面调大，默认 78")
    ap.add_argument("--min-score", type=float, default=0.55,
                    help="OCR 置信度下限，默认 0.55；漏字多就调低")
    ap.add_argument("--bank", default=None,
                    help="图标库目录。默认自动使用 ./iconbank（若存在）")
    ap.add_argument("--no-bank", action="store_true", help="关闭图标识别")
    ap.add_argument("--reinforce", action="store_true",
                    help="高置信命中时收为新变体，让库随使用自动演进")
    ap.add_argument("--no-learn", action="store_true",
                    help="只比对不入库（默认会把识别到的图标自动记进库）")
    ap.add_argument("--layout", default=None, choices=["phone", "desktop"],
                    help="强制布局判定，默认自动")
    ap.add_argument("--ocr-mode", default="balanced",
                    choices=["fast", "balanced", "accurate"],
                    help="文字召回档位：fast 最快，balanced 默认，accurate 最全最慢")
    a = ap.parse_args()
    if a.no_bank and a.bank:
        raise SystemExit("--bank 与 --no-bank 互斥")
    if not os.path.exists(a.image):
        raise SystemExit(f"文件不存在: {a.image}")
    try:
        doc = build(a.image, a.out, gap_tol=a.gap, min_score=a.min_score,
                    bank_path=a.bank, reinforce=a.reinforce,
                    auto_bank=not a.no_bank, learn=not a.no_learn,
                    ocr_mode=a.ocr_mode, force_layout=a.layout)
    except ValueError as exc:
        raise SystemExit(str(exc))
    s = doc["stats"]
    ib = s.get("iconbank")
    if ib is not None:
        print(f"图标库 {ib['entries']} 条目 / {ib['variants']} 变体 / "
              f"待确认 {ib['pending']} 类 | 本次识别 {s.get('icon_recognized', 0)} 个图标")
    print(f"区域 {s['regions']} 个 / 元素 {s['elements']} 个 / OCR {s['ocr_texts']} 条")
    print(f"耗时 {s['timing_ms']['total']} ms "
          f"(检测 {s['timing_ms']['detect']} + OCR {s['timing_ms']['ocr']} "
          f"+ 组装 {s['timing_ms']['assemble']} ms)")
    print(f"输出: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
