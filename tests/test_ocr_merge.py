# -*- coding: utf-8 -*-
"""OCR 合并层：切块、去重、同行冲突消解、乱码过滤（不加载真实引擎）。"""
import numpy as np
import pytest

import ocr_plus as op


# ---------------------------------------------------------------- 几何工具
class TestGeom:
    def test_iou_identical(self):
        assert op._iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)

    def test_iou_disjoint(self):
        assert op._iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    def test_iou_half_overlap(self):
        assert 0.3 < op._iou([0, 0, 10, 10], [5, 0, 15, 10]) < 0.4

    def test_contains(self):
        assert op._contains([0, 0, 100, 50], [10, 10, 90, 40])
        assert not op._contains([10, 10, 90, 40], [0, 0, 100, 50])

    def test_same_line_overlapping(self):
        assert op._same_line([90, 100, 200, 120], [150, 101, 260, 121])

    def test_same_line_stacked(self):
        assert not op._same_line([0, 100, 100, 120], [0, 140, 100, 160])

    def test_same_line_adjacent_small_gap(self):
        # 被切块切断的一整句：间隙远小于行高，应视为同一行
        assert op._same_line([0, 100, 40, 120], [44, 100, 100, 120])

    def test_same_line_far_apart(self):
        # 表格两列：间隙远大于行高，不能并
        assert not op._same_line([0, 100, 40, 120], [400, 100, 500, 120])


# ---------------------------------------------------------------- 字符过滤
class TestCharsOk:
    @pytest.mark.parametrize("txt", ["微信", "App Store", "2026/12/9", "Version 8.0.9",
                                     "指纹、面部与密码", "99+"])
    def test_keeps_normal_text(self, txt):
        assert op._chars_ok(txt) is True

    @pytest.mark.parametrize("txt", ["▓▓▓███", "|||||||", "@@@@@", ""])
    def test_drops_garbage(self, txt):
        assert op._chars_ok(txt) is False


# ---------------------------------------------------------------- 切块
class TestTiles:
    def test_single_tile_is_full_image(self):
        assert list(op._tiles(100, 200, 1, 1)) == [(0, 0, 100, 200)]

    def test_two_by_two(self):
        ts = list(op._tiles(400, 600, 2, 2))
        assert len(ts) == 4
        for x0, y0, x1, y1 in ts:
            assert 0 <= x0 < x1 <= 400
            assert 0 <= y0 < y1 <= 600

    def test_tiles_cover_whole_image(self):
        ts = list(op._tiles(400, 600, 3, 3))
        xs = [t[0] for t in ts] + [t[2] for t in ts]
        ys = [t[1] for t in ts] + [t[3] for t in ts]
        assert min(xs) == 0 and max(xs) == 400
        assert min(ys) == 0 and max(ys) == 600

    def test_tiles_overlap(self):
        ts = list(op._tiles(400, 400, 2, 2))
        left = [t for t in ts if t[0] == 0 and t[1] == 0][0]
        right = [t for t in ts if t[0] > 0 and t[1] == 0][0]
        assert left[2] > right[0]          # 有重叠，避免边界切断

    def test_unscale(self):
        items = [{"text": "a", "bbox": [10, 20, 30, 40], "score": 1.0}]
        out = op._unscale(items, 2.0)
        assert out[0]["bbox"] == [5, 10, 15, 20]

    def test_unscale_noop(self):
        items = [{"text": "a", "bbox": [10, 20, 30, 40], "score": 1.0}]
        assert op._unscale(items, 1.0) is items


# ---------------------------------------------------------------- 去重
class TestFinalize:
    def test_keeps_one_per_area(self):
        items = [
            {"text": "他们，就", "bbox": [100, 100, 200, 120], "score": 0.8},
            {"text": "他们，就想在物资尽力的满", "bbox": [100, 100, 400, 120], "score": 0.9},
        ]
        out = op._finalize(items)
        assert len(out) == 1
        assert out[0]["text"] == "他们，就想在物资尽力的满"

    def test_parallel_lines_kept(self):
        items = [
            {"text": "第一行", "bbox": [0, 0, 100, 20], "score": 0.9},
            {"text": "第二行", "bbox": [0, 40, 100, 60], "score": 0.9},
        ]
        assert len(op._finalize(items)) == 2

    def test_sorted_by_reading_order(self):
        items = [
            {"text": "下", "bbox": [0, 50, 10, 70], "score": 0.9},
            {"text": "上", "bbox": [0, 0, 10, 20], "score": 0.9},
        ]
        assert [t["text"] for t in op._finalize(items)] == ["上", "下"]


# ---------------------------------------------------------------- 集成：假引擎
TABLE = [
    {"text": "为什么六一儿童节要给他们买", "bbox": [20, 100, 380, 130], "score": 0.90},
    {"text": "礼物，是因为本来就没有陪伴", "bbox": [20, 150, 380, 180], "score": 0.88},
    {"text": "他们，就想在物资尽力的满", "bbox": [20, 200, 380, 230], "score": 0.87},
]


def make_fake_run_once(table):
    """模拟检测器：只返回落在当前子图内的文字；跨界时按比例截断（模拟切块切断）。"""
    def _run(self, img, dx=0, dy=0):
        h, w = img.shape[:2]
        out = []
        for it in table:
            b = [it["bbox"][0] - dx, it["bbox"][1] - dy,
                 it["bbox"][2] - dx, it["bbox"][3] - dy]
            ix0, iy0 = max(b[0], 0), max(b[1], 0)
            ix1, iy1 = min(b[2], w), min(b[3], h)
            if ix1 - ix0 <= 4 or iy1 - iy0 <= 4:
                continue
            txt = it["text"]
            cut_l = ix0 > b[0] + 1
            cut_r = ix1 < b[2] - 1
            if cut_l or cut_r:
                frac = (ix1 - ix0) / float(b[2] - b[0])
                k = max(1, int(len(txt) * frac))
                txt = txt[-k:] if cut_l else txt[:k]
            # 与真实 _run_once 的契约一致：返回全局坐标（局部 + 偏移）
            out.append({"text": txt,
                        "bbox": [ix0 + dx, iy0 + dy, ix1 + dx, iy1 + dy],
                        "score": it["score"]})
        return out
    return _run


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(op.OcrPlus, "_run_once", make_fake_run_once(TABLE))
    return op.OcrPlus


class TestRunWithFakeEngine:
    def test_fast_mode_returns_each_line_once(self, fake):
        img = np.zeros((300, 400, 3), np.uint8)
        out = fake(mode="fast").run(img)
        assert len(out) == len(TABLE)
        assert [t["text"] for t in out] == [t["text"] for t in TABLE]

    def test_tiled_mode_does_not_duplicate(self, fake):
        """回归：放大/切块后坐标系不一致会导致同一句话出现多份。"""
        img = np.zeros((300, 400, 3), np.uint8)
        for mode in ("balanced", "accurate"):
            out = fake(mode=mode).run(img)
            texts = [t["text"] for t in out]
            assert len(texts) == len(set(texts)) or all(
                texts.count(t) == 1 for t in texts), f"{mode} 出现重复: {texts}"
            assert len(out) == len(TABLE), f"{mode} 条数 {len(out)} != {len(TABLE)}"

    def test_truncated_line_is_repaired(self, fake):
        """被切块切断的行，应通过并集重识别补回完整文本。"""
        img = np.zeros((300, 400, 3), np.uint8)
        out = fake(mode="balanced").run(img)
        assert "他们，就想在物资尽力的满" in [t["text"] for t in out]

    def test_upscale_path_keeps_single_coordinate_system(self, fake):
        """
        短边 < 620 会触发放大；放大后 base 与切块结果必须仍在同一坐标系，
        否则同一句话会出现"两份、位置差一倍"。
        """
        img = np.zeros((300, 400, 3), np.uint8)     # 短边 300 → 触发 2x
        out = fake(mode="balanced").run(img)
        boxes = [tuple(t["bbox"]) for t in out]
        assert len(boxes) == len(set(boxes))
        # 所有框应仍在原图范围内
        for x1, y1, x2, y2 in boxes:
            assert 0 <= x1 < x2 <= 400
            assert 0 <= y1 < y2 <= 300

    def test_garbage_dropped(self, monkeypatch):
        table = TABLE + [{"text": "▓▓▓▓", "bbox": [20, 250, 120, 270], "score": 0.6}]
        monkeypatch.setattr(op.OcrPlus, "_run_once", make_fake_run_once(table))
        img = np.zeros((300, 400, 3), np.uint8)
        out = op.OcrPlus(mode="fast").run(img)
        assert "▓▓▓▓" not in [t["text"] for t in out]


class TestResolve:
    def test_merge_widens_union_and_keeps_full(self, monkeypatch):
        table = [{"text": "指纹、面部与密码", "bbox": [40, 100, 300, 130], "score": 0.9}]
        monkeypatch.setattr(op.OcrPlus, "_run_once", make_fake_run_once(table))
        o = op.OcrPlus(mode="fast")
        items = [
            {"text": "指纹、", "bbox": [40, 100, 120, 130], "score": 0.8},
            {"text": "面部与密码", "bbox": [120, 100, 300, 130], "score": 0.8},
        ]
        out = o._resolve(np.zeros((300, 400, 3), np.uint8), items)
        assert len(out) == 1

    def test_single_item_untouched(self):
        o = op.OcrPlus(mode="fast")
        items = [{"text": "a", "bbox": [0, 0, 10, 10], "score": 1.0}]
        assert o._resolve(np.zeros((50, 50, 3), np.uint8), items) == items
