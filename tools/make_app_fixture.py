# -*- coding: utf-8 -*-
"""
tools/make_app_fixture.py —— 造一套有区分度的 App 图标测试夹具。

用途：验证图标库真的能「分辨」而不是「精确相等」。
做法：画 8 个互不相同的 glyph 建库，只把其中 5 个放进任务栏（带亮度扰动），
      另 3 个故意不放。合格标准 = 5 个全对 + 3 个未出现的不能误报。
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iconbank import IconBank, imread_u  # noqa: E402

SS = 256
OUT = "fixture"
GLYPH = os.path.join(OUT, "glyphs")
FONT = "C:/Windows/Fonts/msyh.ttc"


def glyph_browser():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([8, 8, SS - 8, SS - 8], fill=(60, 130, 220))
    d.ellipse([40, 40, SS - 40, SS - 40], fill=(255, 255, 255))
    d.ellipse([28, 28, SS - 28, SS - 28], outline=(255, 255, 255), width=14)
    d.pieslice([40, 40, SS - 40, SS - 40], 200, 340, fill=(60, 130, 220))
    return img


def glyph_chat():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, SS - 6, SS - 6], radius=56, fill=(70, 190, 120))
    d.rounded_rectangle([40, 60, SS - 40, 160], radius=26, fill=(255, 255, 255))
    d.polygon([(72, 158), (72, 200), (118, 158)], fill=(255, 255, 255))
    return img


def glyph_music():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([8, 8, SS - 8, SS - 8], fill=(150, 90, 200))
    d.rectangle([146, 46, 168, 160], fill=(255, 255, 255))
    d.ellipse([176, 40, 216, 80], fill=(255, 255, 255))
    d.ellipse([86, 150, 150, 206], fill=(255, 255, 255))
    return img


def glyph_camera():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 56, SS - 6, SS - 20], radius=34, fill=(62, 68, 78))
    d.rounded_rectangle([80, 28, 176, 62], radius=10, fill=(62, 68, 78))
    d.ellipse([78, 86, 178, 186], fill=(240, 242, 245))
    d.ellipse([104, 112, 152, 160], fill=(48, 52, 60))
    d.rectangle([190, 80, 218, 100], fill=(235, 220, 120))
    return img


def glyph_doc():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.polygon([(52, 16), (170, 16), (208, 60), (208, 240), (52, 240)],
              fill=(238, 150, 60))
    d.polygon([(170, 16), (208, 60), (170, 60)], fill=(255, 220, 170))
    for i in range(4):
        y = 96 + i * 34
        d.rectangle([78, y, 182, y + 12], fill=(255, 255, 255))
    return img


def glyph_settings():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    import math
    cx = cy = SS / 2
    for k in range(8):
        a = math.radians(k * 45)
        x = cx + 96 * math.cos(a)
        y = cy + 96 * math.sin(a)
        d.regular_polygon((x, y, 26), n_sides=3, rotation=k * 45, fill=(110, 118, 130))
    d.ellipse([30, 30, SS - 30, SS - 30], fill=(140, 148, 160))
    d.ellipse([92, 92, SS - 92, SS - 92], fill=(250, 250, 252))
    return img


def glyph_terminal():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, SS - 6, SS - 6], radius=30, fill=(26, 28, 32))
    d.line([(64, 78), (108, 122), (64, 166)], fill=(80, 220, 120), width=16)
    d.rectangle([132, 152, 196, 168], fill=(80, 220, 120))
    return img


def glyph_album():
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 6, SS - 6, SS - 6], radius=26, fill=(226, 120, 170))
    d.polygon([(40, 200), (110, 110), (168, 200)], fill=(255, 255, 255))
    d.polygon([(120, 200), (176, 132), (222, 200)], fill=(255, 240, 250))
    d.ellipse([170, 46, 210, 86], fill=(255, 240, 160))
    return img


GLYPHS = {
    "浏览器": glyph_browser,
    "聊天": glyph_chat,
    "音乐": glyph_music,
    "相机": glyph_camera,
    "文档": glyph_doc,
    "设置": glyph_settings,
    "终端": glyph_terminal,
    "相册": glyph_album,
}

ON_TASKBAR = ["浏览器", "聊天", "音乐", "相机", "终端"]
IN_BANK_ONLY = ["文档", "设置", "相册"]


def main():
    os.makedirs(GLYPH, exist_ok=True)
    rng = np.random.default_rng(7)

    bank_dir = os.path.join(OUT, "bank")
    bank = IconBank(bank_dir)
    for name, fn in GLYPHS.items():
        im = fn()
        path = os.path.join(GLYPH, f"{name}.png")
        im.save(path)
        arr = imread_u(path)
        bank.add(arr, name, source="fixture")
    print(f"已建库 {bank.stats()['entries']} 个条目 -> {bank_dir}")

    W, H, TB = 1920, 1080, 48
    canvas = Image.new("RGB", (W, H), (26, 34, 50))
    d = ImageDraw.Draw(canvas)
    for i in range(0, W, 8):
        t = i / W
        d.rectangle([i, 0, i + 8, H],
                    fill=(int(20 + 24 * t), int(28 + 28 * t), int(48 + 30 * t)))
    d.ellipse([W - 620, -240, W + 160, 460], fill=(40, 62, 98))

    # 桌面上的普通彩色方块（不在库中，用来检验是否会误报）
    plain = [(80, (200, 90, 90)), (150, (90, 200, 120)), (220, (230, 190, 80))]
    for i, (cx, col) in enumerate(plain):
        d.rounded_rectangle([cx - 22, 60, cx + 22, 104], radius=6, fill=col)
        d.text((cx - 26, 110), f"资料{i + 1}", font=_font(13), fill=(238, 238, 238))

    d.rectangle([0, H - TB, W, H], fill=(28, 28, 30))
    for i, name in enumerate(ON_TASKBAR):
        g = GLYPHS[name]().resize((32, 32), Image.LANCZOS)
        arr = np.array(g).astype(np.float32)
        rgb = arr[:, :, :3] * float(rng.uniform(0.95, 1.05))
        arr[:, :, :3] = np.clip(rgb, 0, 255)
        g = Image.fromarray(arr.astype(np.uint8))
        x, y = 18 + i * 54, H - TB + 8
        canvas.paste(g, (x, y), g)

    f = _font(12)
    d.text((W - 190, H - TB + 6), "07:05", font=f, fill=(235, 235, 235))
    d.text((W - 190, H - TB + 24), "2026/12/9", font=f, fill=(235, 235, 235))

    shot = os.path.join(OUT, "desktop_apps.png")
    canvas.save(shot)
    print(f"测试截图 -> {shot}")
    print(f"任务栏放置: {ON_TASKBAR}")
    print(f"仅入库未放置: {IN_BANK_ONLY}")


def _font(size):
    try:
        from PIL import ImageFont
        return ImageFont.truetype(FONT, size)
    except Exception:
        from PIL import ImageFont
        return ImageFont.load_default()


if __name__ == "__main__":
    main()
