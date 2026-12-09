# -*- coding: utf-8 -*-
"""测试公共设施：合成图像构造器、路径、临时图标库。"""
import os
import sys

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def font(size):
    """跨平台取字体；都取不到时退回 PIL 默认字体（只支持拉丁字符）。"""
    for p in FONT_CANDIDATES:
        if not os.path.exists(p):
            continue
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------- 合成图像
def solid(w, h, color=(255, 255, 255)):
    return np.full((h, w, 3), color, np.uint8)


def gradient(w, h, c0=(20, 30, 60), c1=(90, 110, 170)):
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        t = y / max(1, h - 1)
        img[y, :] = [int(c0[k] + (c1[k] - c0[k]) * t) for k in range(3)]
    return img


def add_desktop_taskbar(img, slots, color=(28, 28, 30), bar_h=48):
    """在底部画任务栏并放方形图标，返回 (img, 期望 bbox 列表)。"""
    h, w = img.shape[:2]
    img[h - bar_h:, :] = color
    boxes = []
    x = 18
    for i in range(slots):
        cx = x + i * 54
        col = (60 + (i * 37) % 180, 90 + (i * 53) % 150, 120 + (i * 29) % 120)
        x1, y1 = cx, h - bar_h + 8
        x2, y2 = cx + 32, y1 + 32
        img[y1:y2, x1:x2] = col
        boxes.append([x1, y1, x2, y2])
    return img, boxes


def add_tile_grid(img, cols, rows, top, side=48, gap=54, start_x=18,
                  colors=None, labels=None, draw_label=False):
    """画规则图标网格，可选在图标下方写名字。返回 (img, tile bboxes)。"""
    out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(out)
    boxes = []
    for r in range(rows):
        for c in range(cols):
            x = start_x + c * gap
            y = top + r * gap
            col = (colors or (200, 80, 80))
            if isinstance(col, list):
                col = col[(r * cols + c) % len(col)]
            d.rounded_rectangle([x, y, x + side, y + side], radius=8, fill=col)
            d.rectangle([x + 10, y + 10, x + side - 10, y + side - 10],
                        fill=(255, 255, 255))
            boxes.append([x, y, x + side, y + side])
            if draw_label and labels:
                txt = labels[(r * cols + c) % len(labels)]
                d.text((x, y + side + 3), txt, font=font(13), fill=(240, 240, 240))
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR), boxes


def add_dark_panel(img, box, color=(40, 40, 44)):
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = color
    return img


def add_circle(img, cx, cy, r, bgr):
    cv2.circle(img, (int(cx), int(cy)), int(r), bgr, -1)
    return img


def icon_array(size=32, color=(40, 160, 90)):
    """生成一个 32x32 的 RGBA 图标（不透明圆角块 + 白色内块）。"""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=6, fill=color + (255,))
    d.rectangle([size // 4, size // 4, size * 3 // 4, size * 3 // 4],
                fill=(255, 255, 255, 255))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA)


@pytest.fixture
def tmp_bank(tmp_path):
    """空的临时图标库。"""
    from iconbank import IconBank
    return IconBank(str(tmp_path / "bank"))


@pytest.fixture
def data_path():
    def _p(name):
        return os.path.join(DATA, name)
    return _p


def distinct_icon(i, size=64):
    """5 种几何上明显不同的图标，用于"能否互相区分"的测试。"""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pal = [(40, 160, 90), (200, 60, 60), (60, 90, 210), (210, 170, 40), (150, 70, 190)]
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=6, fill=pal[i % 5] + (255,))
    s = size
    if i % 5 == 0:
        d.rectangle([s // 4, s // 4, s * 3 // 4, s * 3 // 4], fill=(255, 255, 255, 255))
    elif i % 5 == 1:
        for k in range(0, s, 12):
            d.line([(0, k), (k, 0)], fill=(255, 255, 255, 255), width=5)
    elif i % 5 == 2:
        d.ellipse([s // 5, s // 5, s * 4 // 5, s * 4 // 5], fill=(255, 255, 255, 255))
    elif i % 5 == 3:
        d.polygon([(s // 2, s // 6), (s * 5 // 6, s * 5 // 6), (s // 6, s * 5 // 6)],
                  fill=(255, 255, 255, 255))
    else:
        d.rectangle([0, s // 2, s, s // 2 + 6], fill=(255, 255, 255, 255))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA)


SCENES = {
    "desktop": "desktop.png",
    "nolabel": "nolabel_phone.png",
    "settings": "settings_ios.jpg",
    "call": "wechat_call.webp",
    "home": "home_messy.jpg",
}


@pytest.fixture(scope="session")
def scene_docs(tmp_path_factory):
    """每个场景只解析一次（OCR 较慢），供多个测试共享。"""
    import desktop_parser as dp
    out = tmp_path_factory.mktemp("scenes")
    docs = {}
    for key, fn in SCENES.items():
        docs[key] = dp.build(
            os.path.join(DATA, fn), out_dir=str(out / key),
            bank_path=None, auto_bank=False, write_files=False,
            learn=False, ocr_mode="fast")
    return docs


@pytest.fixture(scope="session")
def desktop_with_bank(tmp_path_factory):
    """
    桌面场景 + 夹具图标库，用于验证图标命名。

    库要先拷到临时目录再用：解析过程会写 pending 计数与 last_seen，
    直接指向 tests/data/fixture_bank 会把受版本控制的夹具改脏。
    """
    import shutil

    import desktop_parser as dp
    tmp = tmp_path_factory.mktemp("desk_bank")
    bank = str(tmp / "bank")
    shutil.copytree(os.path.join(DATA, "fixture_bank"), bank)
    return dp.build(
        os.path.join(DATA, "desktop.png"), out_dir=str(tmp / "out"),
        bank_path=bank, auto_bank=False,
        write_files=False, learn=False, ocr_mode="fast")
