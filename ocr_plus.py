# -*- coding: utf-8 -*-
"""
ocr_plus.py —— 高召回 OCR 封装。

问题：RapidOCR 对整图会先做缩放，密集小字（手机图标名、设置项标题）会被压丢。
实测某安卓桌面整图只出 28 条，切 3x3 后 40 条；某 iOS 设置页 15 → 26 条。

做法：整图跑一遍拿"干净结果"，再切重叠块跑，把块里独有的补进来。
补入时用 IoU 去重，保证不会把同一行字算两遍。

三档：
  fast      整图一次              ~1.0-1.5s   文本已足够，最省
  balanced  整图 + 2x2 块         ~3-5s       密集小字多拿 1-2 行
  accurate  整图 + 2x3 块         ~5-7s       极端密集才需要

实测提醒：整图一次（fast）的文本质量已经最好，切块主要补极小块的字，
代价是更多块边界噪声——所以默认 balanced，不要盲目上 accurate。
"""
import cv2
import numpy as np

_MODES = {"fast": (1, 1), "balanced": (2, 2), "accurate": (2, 3)}


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter + 1e-6)


def _contains(outer, inner, tol=2):
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def _chars_ok(t, min_ratio=0.5):
    """粗筛乱码：CJK/字母/数字/常用符号之外的比例过高就丢掉。"""
    if not t:
        return False
    good = 0
    for ch in t:
        if ch.isalnum() or ch.isspace() or ch in ".,:%/-+()[]（）【】、。，：·&#'\"":
            good += 1
    return good / max(1, len(t)) >= min_ratio


def _same_line(a, b):
    """
    判断两个框是否属于同一行文字的相邻/重叠片段。

    重叠 → 同一段文字的不同截法；
    紧邻（间隙不超过 0.6 倍行高）→ 被切块切断的一整句，
    例如「指纹、」+「面部与密码」必须能拼回来，否则文字就是残缺的。
    列间距较大的表格/键值对不会被误并（间隙远超该阈值）。
    """
    ya, yb = (a[1] + a[3]) / 2.0, (b[1] + b[3]) / 2.0
    ha, hb = a[3] - a[1], b[3] - b[1]
    if abs(ya - yb) > 0.55 * max(ha, hb, 1):
        return False
    ov = min(a[2], b[2]) - max(a[0], b[0])
    if ov > 0.45 * min(a[2] - a[0], b[2] - b[0]):
        return True
    gap = max(a[0], b[0]) - min(a[2], b[2])
    return gap <= 0.6 * max(ha, hb, 1)


def _unscale(items, scale):
    if scale == 1.0:
        return items
    for t in items:
        t["bbox"] = [int(v / scale) for v in t["bbox"]]
    return items


def _finalize(items):
    """
    同区域只留信息量最大的一条。

    切块 OCR 会在块边界把一行字截半，产生"更短的重复行"；
    按文本长度优先、置信度次之做包含式去重，避免把完整结果挤掉。
    """
    items.sort(key=lambda t: (-len(t["text"]), -t["score"]))
    keep = []
    for t in items:
        if any(_contains(k["bbox"], t["bbox"]) and len(t["text"]) <= len(k["text"])
               for k in keep):
            continue
        if any(_iou(t["bbox"], k["bbox"]) > 0.55 for k in keep):
            continue
        keep.append(t)
    return sorted(keep, key=lambda t: (t["bbox"][1], t["bbox"][0]))


def _tiles(w, h, nx, ny, overlap=0.12):
    if nx == 1 and ny == 1:
        yield 0, 0, w, h
        return
    tw, th = w / nx, h / ny
    ox, oy = tw * overlap, th * overlap
    for j in range(ny):
        for i in range(nx):
            yield (max(0, int(i * tw - ox)), max(0, int(j * th - oy)),
                   min(w, int((i + 1) * tw + ox)), min(h, int((j + 1) * th + oy)))


class OcrPlus:
    def __init__(self, mode="balanced", min_score=0.45):
        self.mode = mode if mode in _MODES else "balanced"
        self.min_score = min_score
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
        return self._engine

    def _run_once(self, img, dx=0, dy=0):
        res, _ = self.engine(img)
        out = []
        for box, text, score in (res or []):
            sc = float(score)
            if sc < self.min_score:
                continue
            txt = str(text).strip()
            if not txt:
                continue
            p = np.array(box, dtype=np.float32)
            out.append({
                "text": txt, "score": round(sc, 3),
                "bbox": [int(p[:, 0].min()) + dx, int(p[:, 1].min()) + dy,
                         int(p[:, 0].max()) + dx, int(p[:, 1].max()) + dy],
            })
        return out

    def _resolve(self, img, items):
        """
        同行重叠的框合并到并集后重新识别一次。

        切块 OCR 会把跨边界的一行切成两段，光靠长度去重会留下一半的字。
        把并集裁出来重跑识别，能拿回完整的一行——这是"文字不能出错"的关键一步。
        """
        if len(items) < 2:
            return items
        used = [False] * len(items)
        out = []
        for i in range(len(items)):
            if used[i]:
                continue
            grp = [i]
            used[i] = True
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                if _same_line(items[i]["bbox"], items[j]["bbox"]):
                    grp.append(j)
                    used[j] = True

            if len(grp) == 1:
                out.append(items[i])
                continue

            bs = [items[k]["bbox"] for k in grp]
            u = [min(b[0] for b in bs), min(b[1] for b in bs),
                 max(b[2] for b in bs), max(b[3] for b in bs)]
            # 横向多留一些：切块产生的框常常左边少一两个字，裁宽一点能还原完整行
            lh = max(8, u[3] - u[1])
            px = max(10, int(lh * 1.1))
            py = max(3, int(lh * 0.25))
            x0 = max(0, u[0] - px); y0 = max(0, u[1] - py)
            x1 = min(img.shape[1], u[2] + px); y1 = min(img.shape[0], u[3] + py)
            best = max((items[k] for k in grp), key=lambda x: (len(x["text"]), x["score"]))
            try:
                res = self._run_once(img[y0:y1, x0:x1])
            except Exception:
                res = []
            if res:
                cand = max(res, key=lambda x: (len(x["text"]), x["score"]))
                if len(cand["text"]) > len(best["text"]):
                    cand["bbox"] = [cand["bbox"][0] + x0, cand["bbox"][1] + y0,
                                    cand["bbox"][2] + x0, cand["bbox"][3] + y0]
                    best = cand
            out.append(best)
        return out

    def run(self, img):
        """返回去重后的文本行，按阅读顺序(上到下、左到右)排序。"""
        h, w = img.shape[:2]

        # 小图先放大：500px 宽的手机截图里状态栏字号只有 10px 左右，
        # 原尺寸送入检测器基本读不出，放大 2 倍能显著提召回。
        scale = 1.0
        if min(h, w) < 620:
            scale = 2.0 if min(h, w) < 420 else 1.6
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_CUBIC)
            h, w = img.shape[:2]

        # 注意：这里不要提前还原坐标。去重/冲突消解必须在同一坐标系（放大后）里做，
        # 否则 base 与切块结果差一个缩放比例，同一段文字会被当成两段保留。
        base = self._run_once(img)
        nx, ny = _MODES[self.mode]
        if nx == 1 and ny == 1:
            out = _finalize([t for t in base if _chars_ok(t["text"])])
            return _unscale(out, scale)

        merged = list(base)
        for (x0, y0, x1, y1) in _tiles(w, h, nx, ny):
            if x1 - x0 < 60 or y1 - y0 < 60:
                continue
            for t in self._run_once(img[y0:y1, x0:x1], dx=x0, dy=y0):
                dup = False
                for m in merged:
                    if _iou(t["bbox"], m["bbox"]) > 0.40:
                        dup = True
                        # 同一处重复出现时保留置信度更高的
                        if t["score"] > m["score"]:
                            m.update(t)
                        break
                    if (t["text"] == m["text"]
                            and abs((t["bbox"][0] + t["bbox"][2]) -
                                    (m["bbox"][0] + m["bbox"][2])) < 12
                            and abs((t["bbox"][1] + t["bbox"][3]) -
                                    (m["bbox"][1] + m["bbox"][3])) < 12):
                        dup = True
                        break
                if not dup:
                    merged.append(t)

        merged = self._resolve(img, merged)
        return _unscale(_finalize([t for t in merged if _chars_ok(t["text"])]), scale)


_default = {}


def run_ocr_plus(img, mode="balanced", min_score=0.45):
    key = (mode, min_score)
    if key not in _default:
        _default[key] = OcrPlus(mode=mode, min_score=min_score)
    return _default[key].run(img)
