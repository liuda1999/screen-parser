# -*- coding: utf-8 -*-
"""补齐手机截图：用 API 生成的缩略图 URL（Wikimedia 推荐做法），长间隔避免 429。"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

UA = "desktop-parser-stresstest/1.0 (contact: local test)"
OUT = "phone-test/images"
API = "https://commons.wikimedia.org/w/api.php"

QUERIES = [
    "iOS home screen icons",
    "iPhone screenshot apps",
    "Android chat app screenshot",
    "mobile app list screenshot",
    "smartphone settings screen",
    "Android file manager screenshot",
    "phone screen with widgets",
    "Android status bar screenshot",
    "iOS app library",
    "smartphone calendar app screenshot",
]


def api(params):
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def search(q, limit=20):
    try:
        d = api({"action": "query", "generator": "search", "gsrsearch": q,
                 "gsrnamespace": 6, "gsrlimit": limit,
                 "prop": "imageinfo", "iiprop": "url|size|mime", "iiurlwidth": 900})
    except Exception as e:
        print(f"  [检索失败] {q}: {e}")
        return []
    out = []
    for p in ((d.get("query") or {}).get("pages") or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") not in ("image/png", "image/jpeg"):
            continue
        w, h = ii.get("width", 0), ii.get("height", 0)
        if not w or not h or w < 700:
            continue
        if not (1.55 <= h / w <= 2.35):
            continue
        out.append({"title": p["title"], "w": w, "h": h,
                    "url": ii.get("thumburl") or ii.get("url")})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    meta_p = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_p, encoding="utf-8")) if os.path.exists(meta_p) else []
    have_titles = {m["title"] for m in meta}
    n_exist = len([f for f in os.listdir(OUT) if f.lower().endswith((".jpg", ".png"))])
    print(f"已有 {n_exist} 张")

    target = max(0, 10 - n_exist)
    if target == 0:
        print("已够 10 张，跳过")
        return
    print(f"还需 {target} 张")

    got = 0
    idx = n_exist
    for q in QUERIES:
        if got >= target:
            break
        cands = search(q)
        print(f"{q}: {len(cands)} 个候选")
        for c in cands:
            if got >= target:
                break
            if c["title"] in have_titles:
                continue
            idx += 1
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", c["title"].replace("File:", ""))[:46]
            fn = f"{idx:02d}_{safe}.png"
            path = os.path.join(OUT, fn)
            try:
                req = urllib.request.Request(c["url"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
            except Exception as e:
                print(f"  跳过 {c['title']}: {e}")
                idx -= 1
                continue
            with open(path, "wb") as f:
                f.write(data)

            import cv2
            import numpy as np
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                os.remove(path)
                idx -= 1
                continue
            meta.append({"file": fn, "title": c["title"], "w": int(im.shape[1]),
                         "h": int(im.shape[0]), "bytes": len(data)})
            have_titles.add(c["title"])
            got += 1
            print(f"  + {fn}  {im.shape[1]}x{im.shape[0]}  {len(data)//1024}KB")
            time.sleep(6)

    json.dump(meta, open(meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n本轮新增 {got} 张，累计 meta {len(meta)} 条")


if __name__ == "__main__":
    main()
