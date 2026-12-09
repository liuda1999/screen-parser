# -*- coding: utf-8 -*-
"""
从百度图片搜索抓手机桌面截图，专挑"杂乱、版本各异"的真实样本做压力测试。

不用维基那种规整演示图——要的是国产 ROM、第三方桌面、各种 DPI、
图标密集、带小组件和卡片、深浅色主题混在一起的真实截图。
"""
import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request

OUT = "phone-test/shots"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")

QUERIES = [
    "手机桌面截图 真实",
    "安卓手机桌面 图标很多",
    "iphone 主屏幕 截图",
    "手机桌面 杂乱 图标",
    "手机app界面截图",
    "微信聊天界面截图",
    "手机设置界面截图",
    "手机负一屏 小组件",
    "老人机 桌面 图标",
    "手机桌面 深色模式",
]


def baidu_images(word, n=30):
    url = ("https://image.baidu.com/search/acjson?tn=resultjson_com"
           f"&word={urllib.parse.quote(word)}&pn=0&rn={n}")
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Referer": "https://image.baidu.com/"})
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read().decode("utf-8", "ignore")
    try:
        d = json.loads(raw.replace("\\'", "'"))
    except Exception:
        return []
    out = []
    for x in d.get("data") or []:
        if not x:
            continue
        w, h = x.get("width") or 0, x.get("height") or 0
        u = x.get("middleURL") or x.get("thumbURL")
        if not u or not w or not h:
            continue
        out.append({"url": u, "w": w, "h": h,
                    "title": re.sub(r"<[^>]+>", "", x.get("fromPageTitleEnc") or "")[:40]})
    return out


def fetch(url, timeout=30):
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Referer": "https://image.baidu.com/"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    os.makedirs(OUT, exist_ok=True)
    meta_p = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else []
    seen = {m["md5"] for m in meta}
    print(f"已有 {len(meta)} 张")

    idx = len(meta)
    for q in QUERIES:
        if len(meta) >= 14:
            break
        try:
            cands = baidu_images(q)
        except Exception as e:
            print(f"[检索失败] {q}: {e}")
            continue
        cands = [c for c in cands if c["w"] >= 700 and 1.45 <= c["h"] / c["w"] <= 2.45]
        print(f"{q}: 竖屏高清候选 {len(cands)}")
        for c in cands:
            if len(meta) >= 14:
                break
            try:
                data = fetch(c["url"])
            except Exception as e:
                print(f"   取图失败 {e}")
                continue
            md5 = hashlib.md5(data).hexdigest()[:12]
            if md5 in seen:
                continue

            import cv2
            import numpy as np
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape[1] < 640:
                continue

            idx += 1
            fn = f"{idx:02d}_{md5}.jpg"
            with open(os.path.join(OUT, fn), "wb") as f:
                f.write(data)
            meta.append({"file": fn, "md5": md5, "query": q,
                         "w": int(im.shape[1]), "h": int(im.shape[0]),
                         "bytes": len(data), "title": c["title"]})
            seen.add(md5)
            print(f"   + {fn}  {im.shape[1]}x{im.shape[0]}  {len(data)//1024}KB  {c['title'][:24]}")
            time.sleep(0.6)

    meta.sort(key=lambda m: m["file"])
    json.dump(meta, open(meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n共 {len(meta)} 张 -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
