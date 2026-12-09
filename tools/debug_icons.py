# -*- coding: utf-8 -*-
"""tools/debug_icons.py —— 打印任务栏每个槽位的 top-N 候选与分数，用于调阈值。"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from desktop_parser import detect_taskbar_top, imread_unicode, taskbar_slots  # noqa: E402
from iconbank import IconBank, prep, score_pair, dhash, hamming            # noqa: E402


def main():
    if len(sys.argv) < 3:
        raise SystemExit("用法: python tools/debug_icons.py <截图> <图标库目录>")
    img_path, bank_dir = sys.argv[1], sys.argv[2]
    img = imread_unicode(img_path)
    h, w = img.shape[:2]
    top = detect_taskbar_top(img) or h
    bank = IconBank(bank_dir)

    print(f"任务栏上边界 y={top}，带宽 {h - top}px，库内 {len(bank._cache)} 个条目\n")
    slots = taskbar_slots(img, top)
    for i, s in enumerate(slots):
        x1, y1, x2, y2 = s
        patch = img[y1:y2, x1:x2]
        norm = prep(patch)
        if norm is None:
            print(f"槽位{i} {s} -> 归一化失败")
            continue
        qh = dhash(norm)
        rows = []
        for c in bank._cache:
            best = max(score_pair(norm, im, mk) for im, mk in zip(c["imgs"], c["masks"]))
            rows.append((best, c["entry"]["name"],
                         hamming(qh, c["dh"])))
        rows.sort(reverse=True)
        print(f"槽位{i} bbox={s} 裁剪={patch.shape[1]}x{patch.shape[0]} "
              f"归一={norm.shape[1]}x{norm.shape[0]}")
        for r in rows[:4]:
            print(f"    {r[1]:<8} score={r[0]:.3f} dh={r[2]}")
        print()


if __name__ == "__main__":
    main()
