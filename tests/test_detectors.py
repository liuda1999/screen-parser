# -*- coding: utf-8 -*-
"""几何检测层：任务栏、槽位、图标判定、按钮、面板、卡片、图标外框。"""
import cv2
import numpy as np
import pytest

import desktop_parser as dp
from conftest import (add_circle, add_dark_panel, add_desktop_taskbar,
                      add_tile_grid, gradient, icon_array, solid)


# ---------------------------------------------------------------- 任务栏
class TestTaskbarTop:
    def test_detects_bottom_band(self):
        img = gradient(600, 400)
        img, _ = add_desktop_taskbar(img, 0)
        # 用满布图标的任务栏，单色程度才够
        img[352:, :] = (28, 28, 30)
        top = dp.detect_taskbar_top(img)
        assert top is not None
        assert abs(top - 352) <= 6

    def test_no_band_returns_none_or_late(self):
        img = gradient(600, 400)
        top = dp.detect_taskbar_top(img)
        assert top is None or top > 380


# ---------------------------------------------------------------- 布局
class TestLayout:
    def test_portrait_is_phone(self):
        assert dp.detect_layout(np.zeros((1600, 900, 3), np.uint8)) == "phone"

    def test_landscape_with_taskbar_is_desktop(self):
        img = gradient(1000, 600)
        img, _ = add_desktop_taskbar(img, 6)
        assert dp.detect_layout(img) == "desktop"

    def test_landscape_with_clean_bottom_is_phone(self):
        """应用详情页：横版、底部纯白无图标 → 手机。"""
        img = solid(500, 375, (250, 250, 250))
        img[:60, :] = (240, 240, 240)
        assert dp.detect_layout(img) == "phone"

    @pytest.mark.parametrize("force", ["phone", "desktop"])
    def test_force_overrides(self, force):
        img = np.zeros((1600, 900, 3), np.uint8)
        assert dp.detect_layout(img, force=force) == force

    def test_square_is_desktop(self):
        assert dp.detect_layout(np.zeros((800, 800, 3), np.uint8)) == "desktop"


# ---------------------------------------------------------------- 槽位
class TestTaskbarSlots:
    def test_six_slots_found(self):
        img = gradient(800, 400)
        img, expect = add_desktop_taskbar(img, 6)
        slots = dp.taskbar_slots(img, 352)
        assert len(slots) == 6
        for got, exp in zip(slots, expect):
            cx_g = (got[0] + got[2]) / 2
            cx_e = (exp[0] + exp[2]) / 2
            assert abs(cx_g - cx_e) <= 6, f"{got} vs {exp}"

    def test_slots_are_square(self):
        img = gradient(800, 400)
        img, _ = add_desktop_taskbar(img, 5)
        for x1, y1, x2, y2 in dp.taskbar_slots(img, 352):
            assert abs((x2 - x1) - (y2 - y1)) <= 2

    def test_exclude_x_removes_region(self):
        img = gradient(800, 400)
        img, _ = add_desktop_taskbar(img, 6)
        slots = dp.taskbar_slots(img, 352, exclude_x=[200, 800])
        assert len(slots) < 6
        assert all(s[2] <= 205 for s in slots)

    def test_empty_band(self):
        assert dp.taskbar_slots(gradient(800, 400), 352) == []


# ---------------------------------------------------------------- 图标判定
class TestIconLike:
    def test_solid_square_is_icon(self):
        img = solid(200, 200, (250, 250, 250))
        img[50:130, 50:130] = (40, 160, 90)
        assert dp.icon_like(img, [50, 50, 130, 130])

    def test_thin_text_line_is_not_icon(self):
        img = solid(200, 200, (250, 250, 250))
        img[95:110, 20:180] = (30, 30, 30)      # 细长横条
        assert not dp.icon_like(img, [20, 95, 180, 110])

    def test_tiny_box_rejected(self):
        assert not dp.icon_like(solid(50, 50), [0, 0, 10, 10])

    def test_extreme_aspect_rejected(self):
        img = solid(200, 200, (250, 250, 250))
        img[50:70, 50:150] = (40, 160, 90)
        assert not dp.icon_like(img, [50, 50, 150, 70])


# ---------------------------------------------------------------- 色块
class TestIconBlobs:
    def test_grid_of_tiles(self):
        img = gradient(500, 700)
        img, expect = add_tile_grid(img, 4, 5, top=60, side=48, gap=110, start_x=40)
        blobs = dp.detect_icon_blobs(img, 0, 700)
        assert len(blobs) >= 15, f"只找到 {len(blobs)} 个"

    def test_flat_image_returns_few(self):
        assert len(dp.detect_icon_blobs(solid(600, 600, (120, 120, 120)), 0, 600)) < 4


# ---------------------------------------------------------------- 按钮
class TestButtons:
    def test_two_circles_detected_with_color(self):
        img = solid(400, 200, (245, 245, 245))
        add_circle(img, 120, 100, 26, (50, 50, 200))    # 红
        add_circle(img, 260, 100, 26, (60, 190, 70))    # 绿
        btns = dp.detect_buttons(img, 0, 200)
        assert len(btns) == 2
        assert {b["color"] for b in btns} == {"红", "绿"}

    def test_gray_background_ignored(self):
        img = solid(400, 200, (245, 245, 245))
        assert dp.detect_buttons(img, 0, 200) == []

    def test_huge_region_ignored(self):
        img = solid(400, 200, (245, 245, 245))
        img[20:180, 20:380] = (50, 50, 200)
        assert dp.detect_buttons(img, 0, 200) == []


# ---------------------------------------------------------------- 面板/卡片
class TestPanels:
    def test_dark_card_on_white(self):
        img = solid(500, 400, (250, 250, 250))
        add_dark_panel(img, [20, 40, 480, 180])
        panels = dp.detect_panels(img, 0, 400)
        assert panels, "未检出面板"
        x1, y1, x2, y2 = panels[0]
        assert abs(x1 - 20) <= 12 and abs(y1 - 40) <= 12
        assert abs(x2 - 480) <= 12 and abs(y2 - 180) <= 12

    def test_uniform_image_no_panel(self):
        assert dp.detect_panels(solid(500, 400, (250, 250, 250)), 0, 400) == []


class TestCards:
    def test_flat_bubble_on_textured_bg(self):
        # 真实壁纸有纹理；纯平滑渐变会让整幅图都"平坦"，检测退化为 0
        rng = np.random.default_rng(7)
        img = gradient(400, 600, (30, 30, 40), (60, 60, 80)).astype(np.int16)
        img += rng.integers(-18, 18, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.rectangle(img, (30, 100), (330, 180), (205, 205, 208), -1)
        cards = dp.detect_cards(img, 0, 400)
        assert cards
        x1, y1, x2, y2 = cards[0]
        assert abs(x1 - 30) <= 14 and abs(y1 - 100) <= 14


# ---------------------------------------------------------------- 外框精修
class TestRefineIconBox:
    def test_finds_block_above_label(self):
        img = solid(200, 300, (250, 250, 250))
        img[80:160, 60:140] = (40, 160, 90)
        box = dp.refine_icon_box(img, [70, 168, 130, 186], search_h=120, win_half=70)
        assert box is not None
        cx = (box[0] + box[2]) / 2
        assert abs(cx - 100) <= 8
        assert box[3] <= 170

    def test_no_content_returns_none(self):
        img = solid(200, 300, (250, 250, 250))
        assert dp.refine_icon_box(img, [70, 168, 130, 186], search_h=60) is None


# ---------------------------------------------------------------- 桌面图标外框
class TestBuildDesktopIcons:
    def test_associates_labels_with_icons(self):
        img = solid(400, 500, (250, 250, 250))
        labels = []
        for i in range(3):
            x = 40 + i * 120
            img[100:180, x:x + 80] = (40 + i * 40, 120, 200 - i * 40)
            labels.append({"text": f"图标{i}", "score": 0.9,
                           "bbox": [x, 190, x + 80, 208]})
        icons, consumed = dp.build_desktop_icons(img, labels, 0, 500)
        assert len(icons) == 3
        assert len(consumed) == 3
        for ic in icons:
            assert ic["name"].startswith("图标")

    def test_badge_not_used_as_name(self):
        img = solid(400, 500, (250, 250, 250))
        img[100:180, 40:120] = (40, 160, 90)
        labels = [{"text": "99+", "score": 0.9, "bbox": [40, 190, 120, 208]}]
        icons, _ = dp.build_desktop_icons(img, labels, 0, 500)
        if icons:
            assert icons[0]["name"] is None
            assert icons[0]["badge"] == "99+"
