# -*- coding: utf-8 -*-
"""从 Wikimedia Commons 抓手机桌面截图，要求足够分辨率，去重后落盘。"""
import json
import os
import re
import urllib.parse
import time
import urllib.request

UA = "desktop-parser-stresstest/1.0 (research; contact: local)"
OUT = "phone-test/images"
API = "https://commons.wikimedia.org/w/api.php"

QUERIES = [
    "Android home screen",
    "Android launcher screenshot",
    "iOS home screen",
    "iPhone home screen screenshot",
    "Android app drawer",
    "smartphone screenshot menu",
    "Android settings screenshot",
    "mobile app chat screenshot",
    "iOS control center screenshot",
    "Android notification shade",
    "smartphone home screen wallpaper icons",
    "Android material design app screenshot",
]


def api(params):
    params = dict(params, format="json")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def search(q, limit=25):
    try:
        d = api({
            "action": "query", "generator": "search",
            "gsrsearch": q, "gsrnamespace": 6, "gsrlimit": limit,
            "prop": "imageinfo", "iiprop": "url|size|mime",
        })
    except Exception as e:
        print(f"  [跳过] {q}: {e}")
        return []
    pages = (d.get("query") or {}).get("pages") or {}
    out = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") not in ("image/png", "image/jpeg"):
            continue
        w, h = ii.get("width", 0), ii.get("height", 0)
        if not w or not h:
            continue
        out.append({"title": p["title"], "url": ii["url"], "w": w, "h": h})
    return out


def is_portrait_phone(w, h):
    if w < 700:
        return False
    ar = h / w
    return 1.55 <= ar <= 2.35


def main():
    os.makedirs(OUT, exist_ok=True)
    seen_titles, picked = set(), []

    for q in QUERIES:
        cands = [c for c in search(q) if is_portrait_phone(c["w"], c["h"])]
        cands.sort(key=lambda c: -(c["w"] * c["h"]))
        print(f"{q}: 候选 {len(cands)} 张（已按分辨率排序）")
        for c in cands[:3]:
            if c["title"] in seen_titles:
                continue
            seen_titles.add(c["title"])
            picked.append(c)
        if len(picked) >= 16:
            break

    meta = []
    mp = os.path.join(OUT, "meta.json")
    if os.path.exists(mp):
        try:
            meta = json.load(open(mp, encoding="utf-8"))
        except Exception:
            meta = []
    for i, c in enumerate(picked[:14], 1):
        ext = ".png" if c["url"].lower().endswith(".png") else ".jpg"
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", c["title"].replace("File:", ""))[:50]
        fn = f"{i:02d}_{safe}{ext}"
        path = os.path.join(OUT, fn)
        if os.path.exists(path):
            continue
        data = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(c["url"], headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except Exception as e:
                if "429" in str(e):
                    wait = 12 * (attempt + 1)
                    print(f"  限流，等 {wait}s 重试 {fn}")
                    time.sleep(wait)
                    continue
                print(f"  失败 {fn}: {e}")
                break
        if data is None:
            continue
        try:
            with open(path, "wb") as f:
                f.write(data)
            time.sleep(2.0)
            meta.append({"file": fn, "title": c["title"], "w": c["w"], "h": c["h"],
                         "bytes": len(data), "src": c["url"].split("?")[0]})
            print(f"  下载 {fn}  {c['w']}x{c['h']}  {len(data)//1024}KB")
        except Exception as e:
            print(f"  失败 {fn}: {e}")

    have = {m["file"] for m in meta}
    meta = [m for m in meta if m["file"] in have]
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"\n共 {len(meta)} 张")


if __name__ == "__main__":
    main()
