# -*- coding: utf-8 -*-
"""对手机截图批量跑解析，输出各项指标与标注图，供人眼复核。"""
import json
import os
import sys

import cv2
import numpy as np

import os as _os
OCR_MODE = _os.environ.get('OCR_MODE', 'fast')
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from desktop_parser import build  # noqa: E402

SHOTS = "phone-test/shots"
OUT = "phone-test/result"

# 经人工看图筛选，剔掉风景照和纯图标素材图
KEEP = ["02", "03", "04", "05", "09", "10", "11", "12", "13", "14"]
NOTE = {
    "02": ("安卓桌面·浅色·图标密集", "desktop"),
    "03": ("安卓桌面·深色壁纸", "desktop"),
    "04": ("安卓桌面·浅色·分类文件夹", "desktop"),
    "05": ("iPhone桌面·实拍含机身", "desktop"),
    "09": ("微信聊天·绿底气泡", "chat"),
    "10": ("微信聊天·实拍含机身", "chat"),
    "11": ("iOS 设置列表", "list"),
    "12": ("iOS 辅助触控设置", "list"),
    "13": ("iOS 设置·深色", "list"),
    "14": ("iOS 设置·深色 App 列表", "list"),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(os.listdir(SHOTS))
    pick = [f for f in files if f[:2] in KEEP and f.lower().endswith((".jpg", ".png"))]

    rows = []
    annots = []
    for f in pick:
        k = f[:2]
        p = os.path.join(SHOTS, f)
        doc = build(p, out_dir=os.path.join(OUT, k), bank_path=None,
                    auto_bank=False, write_files=True, ocr_mode=OCR_MODE)
        s = doc["stats"]
        regions = doc["regions"]
        n_icon = sum(1 for e in doc["elements"] if e["type"] in ("desktop_icon", "app_icon", "list_row"))
        n_task = sum(1 for e in doc["elements"] if e["type"] == "taskbar_app")
        scores = [e["score"] for e in doc["elements"] if e["type"] == "text"]
        rows.append({
            "id": k, "desc": NOTE.get(k, ("", ""))[0],
            "kind": NOTE.get(k, ("", ""))[1],
            "size": f"{doc['image']['width']}x{doc['image']['height']}",
            "ocr": s["ocr_texts"],
            "avg_score": round(float(np.mean(scores)), 3) if scores else 0.0,
            "regions": [(r["label"], len(r["elements"])) for r in regions],
            "icons": n_icon, "taskbar": n_task,
            "ms": s["timing_ms"]["total"],
        })
        ap = os.path.join(OUT, k, "desktop_som.png")
        if os.path.exists(ap):
            annots.append((k, ap))
        print(f"{k} {rows[-1]['desc']:<22} OCR={s['ocr_texts']:>3} "
              f"图标={n_icon:>2} 区域={len(regions)} {s['timing_ms']['total']}ms")

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=1)

    # 结果总览图
    cells = []
    for k, ap in annots:
        im = cv2.imread(ap)
        if im is None:
            continue
        h, w = im.shape[:2]
        s = 520 / h
        im = cv2.resize(im, (max(1, int(w * s)), 520))
        im = cv2.copyMakeBorder(im, 24, 4, 4, 4, cv2.BORDER_CONSTANT, value=(28, 28, 28))
        cv2.putText(im, k, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cells.append(im)
    if cells:
        cols = 5
        rows_img = []
        for i in range(0, len(cells), cols):
            row = cells[i:i + cols]
            wmax = max(c.shape[1] for c in row)
            row = [cv2.copyMakeBorder(c, 0, 0, 0, wmax - c.shape[1],
                                      cv2.BORDER_CONSTANT, value=(28, 28, 28)) for c in row]
            rows_img.append(np.hstack(row))
        wmax = max(r.shape[1] for r in rows_img)
        rows_img = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1],
                                       cv2.BORDER_CONSTANT, value=(28, 28, 28))
                    for r in rows_img]
        sheet = np.vstack(rows_img)
        cv2.imwrite(os.path.join("phone-test", "result_sheet.png"), sheet)
        print("总览 ->", os.path.abspath("phone-test/result_sheet.png"))


if __name__ == "__main__":
    main()
