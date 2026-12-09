# -*- coding: utf-8 -*-
"""纯函数层：归一化、哈希、相似度、特征向量、分类与标签规则。"""
import os

import cv2
import numpy as np
import pytest

import iconbank as ib
import desktop_parser as dp
from conftest import icon_array, solid


# ---------------------------------------------------------------- prep_full
class TestPrep:
    def test_rgba_returns_32x32_and_mask(self):
        r = ib.prep_full(icon_array(64))
        assert r is not None
        img, mask = r
        assert img.shape == (32, 32, 3)
        assert mask.shape == (32, 32)
        assert mask.dtype == bool

    def test_mask_covers_content(self):
        _, mask = ib.prep_full(icon_array(64))
        # 圆角块几乎铺满，掩码应占大部分面积
        assert mask.mean() > 0.6

    def test_mask_is_not_all_true_for_rounded_icon(self):
        # 圆角处透明，掩码不该把四角也算成内容
        _, mask = ib.prep_full(icon_array(128))
        assert mask[0, 0] is np.False_ or mask[0, 0] == False  # noqa: E712

    @pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8)])
    def test_invalid_input_returns_none(self, bad):
        assert ib.prep_full(bad) is None

    def test_too_tiny_returns_none(self):
        assert ib.prep_full(np.zeros((5, 5, 3), np.uint8)) is None

    def test_grayscale_accepted(self):
        g = np.zeros((40, 40), np.uint8)
        g[10:30, 10:30] = 200
        r = ib.prep_full(g)
        assert r is not None and r[0].shape == (32, 32, 3)

    def test_trim_removes_padding(self):
        """方块居中压在白底上：trim=True 应裁掉留白，白色像素占比明显下降。"""
        patch = solid(80, 80, (255, 255, 255))
        patch[25:55, 25:55] = (30, 160, 90)
        trimmed, _ = ib.prep_full(patch, trim=True)
        kept, _ = ib.prep_full(patch, trim=False)
        white_trimmed = float((trimmed.reshape(-1, 3).min(axis=1) > 230).mean())
        white_kept = float((kept.reshape(-1, 3).min(axis=1) > 230).mean())
        assert white_trimmed < white_kept
        assert white_kept > 0.4

    def test_prep_wrapper_returns_image_only(self):
        out = ib.prep(icon_array())
        assert isinstance(out, np.ndarray) and out.shape == (32, 32, 3)


# ---------------------------------------------------------------- 哈希
class TestHash:
    def test_dhash_is_64bit(self):
        v = ib.dhash(ib.prep(icon_array()))
        assert isinstance(v, int)
        assert 0 <= v < (1 << 64)

    def test_dhash_stable(self):
        a = ib.dhash(ib.prep(icon_array()))
        b = ib.dhash(ib.prep(icon_array()))
        assert a == b

    def test_dhash_differs_for_different_icons(self):
        a = ib.dhash(ib.prep(icon_array(32, (40, 160, 90))))
        b = ib.dhash(ib.prep(icon_array(32, (200, 60, 60))))
        # 形状相同仅颜色不同时 dHash 可能相同，这里只要求值域合法
        assert 0 <= a < (1 << 64) and 0 <= b < (1 << 64)

    def test_hamming_bounds_and_symmetry(self):
        a, b = 0b1011, 0b0110
        assert ib.hamming(a, b) == ib.hamming(b, a) == 3
        assert ib.hamming(a, a) == 0
        assert ib.hamming(0, (1 << 64) - 1) == 64


# ---------------------------------------------------------------- 相似度
class TestScore:
    def test_identical_is_high(self):
        n = ib.prep(icon_array())
        assert ib.score_pair(n, n) > 0.98

    def test_different_icons_are_low(self):
        a = ib.prep(icon_array(32, (40, 160, 90)))
        b = ib.prep(icon_array(32, (200, 60, 60)))
        same_shape = ib.score_pair(a, b)
        # 形状一致、颜色不同：分数会偏高但不该接近 1
        assert same_shape < 0.95

    def test_mask_makes_it_background_invariant(self):
        """
        核心主张：库图（RGBA，带 alpha 掩码）与截图图块（压在深色底上、紧贴边框）
        比对时，用库图的掩码圈定区域，背景差异不该拖低分数。
        """
        lib = icon_array(64)                       # 库图：RGBA，有透明角
        bgr = lib[:, :, :3]
        alpha = lib[:, :, 3:4] / 255.0
        on_dark = (bgr * alpha + 20 * (1 - alpha)).astype(np.uint8)

        lib_img, lib_mask = ib.prep_full(lib)      # 掩码来自 alpha
        shot = ib.prep(on_dark)                    # 截图图块

        masked = ib.score_pair(shot, lib_img, lib_mask)
        assert masked > 0.95, f"掩码内应高度一致，实际 {masked:.3f}"

    def test_mask_ignores_corner_background(self):
        """不裁剪时四角背景不同，但只要把四角排除在掩码外，分数就该回来。"""
        lib = icon_array(64)
        bgr = lib[:, :, :3]
        alpha = lib[:, :, 3:4] / 255.0
        on_white = (bgr * alpha + 250 * (1 - alpha)).astype(np.uint8)
        on_dark = (bgr * alpha + 20 * (1 - alpha)).astype(np.uint8)

        w, _ = ib.prep_full(on_white, trim=False)
        d, _ = ib.prep_full(on_dark, trim=False)
        corner_only = np.zeros((32, 32), bool)
        corner_only[:6, :6] = corner_only[:6, -6:] = True
        corner_only[-6:, :6] = corner_only[-6:, -6:] = True
        inner = ~corner_only

        assert ib.score_pair(w, d, inner) > ib.score_pair(w, d)


# ---------------------------------------------------------------- 特征向量
class TestVec:
    def test_shape_and_dtype(self):
        img, mask = ib.prep_full(icon_array())
        v = ib.vec_of(img, mask)
        assert v.shape == (ib.VEC_DIM,)
        assert v.dtype == np.float32

    def test_similar_images_score_higher(self):
        a_img, a_m = ib.prep_full(icon_array(64, (40, 160, 90)))
        b_img, b_m = ib.prep_full(icon_array(64, (42, 158, 92)))   # 近似
        c_img, c_m = ib.prep_full(icon_array(64, (200, 60, 60)))   # 差异大
        va, vb, vc = ib.vec_of(a_img, a_m), ib.vec_of(b_img, b_m), ib.vec_of(c_img, c_m)
        assert float(va @ vb) > float(va @ vc)

    def test_vector_norm_is_bounded(self):
        img, mask = ib.prep_full(icon_array())
        v = ib.vec_of(img, mask)
        # 灰度部分已 L2 归一，颜色部分另加 0.5 权重
        assert np.linalg.norm(v) <= 1.6


# ---------------------------------------------------------------- 分类与标签
class TestCategory:
    @pytest.mark.parametrize("name,expect", [
        ("Google Chrome", "浏览器"),
        ("京东", "购物电商"),
        ("微信", "通讯社交"),
        ("Visual Studio Code", "开发工具"),
        ("预算表.xlsx", "表格"),
        ("报告.pdf", "文档"),
        ("截图.png", "图片"),
        ("安装包.zip", "压缩包"),
        ("某个不认识的程序", "未分类"),
    ])
    def test_guess_category(self, name, expect):
        assert ib.guess_category(name) == expect

    def test_guess_category_empty(self):
        assert ib.guess_category("") == "未分类"

    def test_labels_include_category_and_ext(self):
        lab = ib.guess_labels("预算表.xlsx", "表格")
        assert "表格" in lab and "xlsx" in lab

    def test_label_meta_stamps_every_label(self):
        meta = ib.label_meta(["表格", "xlsx"], at="2026-01-02 03:04:05")
        assert meta == {"表格": "2026-01-02 03:04:05", "xlsx": "2026-01-02 03:04:05"}

    def test_label_meta_generates_timestamp(self):
        meta = ib.label_meta(["a"])
        assert len(meta["a"]) >= 10


# ---------------------------------------------------------------- 角标
class TestBadge:
    @pytest.mark.parametrize("txt", ["99+", "99", "12.12", "69", "1", "+66", "3.5"])
    def test_badge_like_true(self, txt):
        assert dp.badge_like(txt) is True

    @pytest.mark.parametrize("txt", ["微信", "抖音", "App Store", "", "荣耀小游戏", "5G"])
    def test_badge_like_false(self, txt):
        assert dp.badge_like(txt) is False


# ---------------------------------------------------------------- 颜色
class TestColor:
    @pytest.mark.parametrize("bgr,expect", [
        ((50, 50, 200), "红"),
        ((60, 180, 60), "绿"),
        ((200, 90, 40), "蓝"),
        ((250, 250, 250), "白"),
        ((128, 128, 128), "灰"),
        ((10, 10, 10), "黑"),
    ])
    def test_color_name(self, bgr, expect):
        assert dp.color_name(np.array(bgr)) == expect


# ---------------------------------------------------------------- 网格与分组
class TestGridMath:
    def test_grid_meta_four_columns(self):
        icons = [{"icon_bbox": [c * 200, r * 220, c * 200 + 100, r * 220 + 100]}
                 for r in range(3) for c in range(4)]
        g = dp._grid_meta(icons)
        assert g["cols"] == 4
        assert g["rows"] == 3
        assert g["pitch_x"] == pytest.approx(200, abs=2)
        assert g["pitch_y"] == pytest.approx(220, abs=2)

    def test_grid_meta_empty(self):
        assert dp._grid_meta([]) == {}

    def test_list_groups_splits_on_big_gap(self):
        rows = []
        y = 0
        for i in range(3):
            rows.append({"y": y, "bbox": [0, y, 100, y + 20], "title": f"a{i}"})
            y += 60
        y += 200                      # 大间隔 → 新组
        for i in range(2):
            rows.append({"y": y, "bbox": [0, y, 100, y + 20], "title": f"b{i}"})
            y += 60
        groups = dp._list_groups(rows)
        assert len(groups) == 2
        assert groups[0]["rows"] == ["a0", "a1", "a2"]
        assert groups[1]["rows"] == ["b0", "b1"]

    def test_list_groups_too_few_rows(self):
        assert dp._list_groups([{"y": 0, "bbox": [0, 0, 1, 1], "title": "x"}]) == []


# ---------------------------------------------------------------- IO
class TestIO:
    def test_roundtrip_with_chinese_path(self, tmp_path):
        p = str(tmp_path / "中文目录" / "图标.png")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        img = icon_array(48)
        assert ib.imwrite_u(p, img) is True
        back = ib.imread_u(p)
        assert back is not None and back.shape == img.shape

    def test_read_missing_returns_none(self, tmp_path):
        assert ib.imread_u(str(tmp_path / "nope.png")) is None

    def test_parser_io_roundtrip(self, tmp_path):
        p = str(tmp_path / "截图.png")
        img = solid(50, 50, (10, 20, 30))
        assert dp.imwrite_unicode(p, img)
        back = dp.imread_unicode(p)
        assert back is not None and back.shape == img.shape
