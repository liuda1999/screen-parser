# -*- coding: utf-8 -*-
"""命令行入口：真实跑子进程，验证用户实际使用的路径。"""
import json
import os
import subprocess
import sys

import cv2

import pytest

from conftest import ROOT

PY = sys.executable


def make_icon(path, color=(60, 150, 100), size=64):
    """造一张有内容的图标（纯色块无法入库：没有可比的图形）。"""
    import cv2
    import numpy as np
    im = np.full((size, size, 3), 250, np.uint8)
    cv2.rectangle(im, (8, 8), (size - 8, size - 8), color, -1)
    cv2.circle(im, (size // 2, size // 2), size // 6, (255, 255, 255), -1)
    cv2.imwrite(path, im)
    return path


def make_icon(path, color=(60, 150, 100), size=64):
    """造一张有内容的图标（纯色块无法入库：没有可比的图形）。"""
    import cv2
    import numpy as np
    im = np.full((size, size, 3), 250, np.uint8)
    cv2.rectangle(im, (8, 8), (size - 8, size - 8), color, -1)
    cv2.circle(im, (size // 2, size // 2), size // 6, (255, 255, 255), -1)
    cv2.imwrite(path, im)
    return path


def run(args, expect=0, timeout=120):
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    assert p.returncode == expect, \
        f"exit={p.returncode}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
    return p.stdout + p.stderr


class TestIconbankCli:
    def test_help(self):
        out = run(["iconbank.py", "--help"])
        for cmd in ("bootstrap", "ls", "pending", "label", "add", "variant",
                    "bench", "export", "stats"):
            assert cmd in out

    def test_add_then_ls_then_stats(self, tmp_path):
        bank = str(tmp_path / "b")
        img = str(tmp_path / "i.png")
        make_icon(img, (60, 150, 100))
        out = run(["iconbank.py", "--bank", bank, "add", img, "微信", "--tag", "默认"])
        assert "已入库" in out
        out = run(["iconbank.py", "--bank", bank, "ls"])
        assert "微信" in out and "通讯社交" in out
        out = run(["iconbank.py", "--bank", bank, "stats"])
        assert "条目 1" in out

    def test_pending_then_label(self, tmp_path):
        bank = str(tmp_path / "b")
        img = make_icon(str(tmp_path / "i.png"), (80, 80, 200))
        # 直接写一条待确认
        from iconbank import IconBank
        b = IconBank(bank)
        arr = cv2.imread(img)
        pk = b.add_pending(arr)
        out = run(["iconbank.py", "--bank", bank, "pending"])
        assert pk in out
        out = run(["iconbank.py", "--bank", bank, "label", pk, "邮件"])
        assert "已入库" in out
        out = run(["iconbank.py", "--bank", bank, "ls"])
        assert "邮件" in out

    def test_variant_command(self, tmp_path):
        bank = str(tmp_path / "b")
        a = make_icon(str(tmp_path / "a.png"), (200, 60, 60))
        c = make_icon(str(tmp_path / "c.png"), (60, 60, 200))
        run(["iconbank.py", "--bank", bank, "add", a, "京东"])
        out = run(["iconbank.py", "--bank", bank, "variant", "京东", c, "--tag", "618"])
        assert "已追加变体" in out
        out = run(["iconbank.py", "--bank", bank, "ls"])
        assert "v=2" in out

    def test_export_writes_dict(self, tmp_path):
        bank = str(tmp_path / "b")
        a = make_icon(str(tmp_path / "a.png"), (200, 60, 60))
        run(["iconbank.py", "--bank", bank, "add", a, "京东"])
        out_path = str(tmp_path / "dict.json")
        run(["iconbank.py", "--bank", bank, "export", "--out", out_path])
        data = json.load(open(out_path, encoding="utf-8"))
        assert len(data) == 1
        rec = next(iter(data.values()))
        assert rec["name"] == "京东" and "label_meta" in rec

    def test_bench(self, tmp_path):
        bank = str(tmp_path / "b")
        for i in range(3):
            p = make_icon(str(tmp_path / f"{i}.png"), (40 + i * 60, 90, 160))
            run(["iconbank.py", "--bank", bank, "add", p, f"应用{i}"])
        out = run(["iconbank.py", "--bank", bank, "bench", "--repeat", "10"])
        assert "单次查询" in out

    def test_ls_category_filter(self, tmp_path):
        bank = str(tmp_path / "b")
        p1 = make_icon(str(tmp_path / "1.png"), (200, 60, 60))
        p2 = make_icon(str(tmp_path / "2.png"), (60, 200, 60))
        run(["iconbank.py", "--bank", bank, "add", p1, "京东"])
        run(["iconbank.py", "--bank", bank, "add", p2, "微信"])
        out = run(["iconbank.py", "--bank", bank, "ls", "--category", "购物电商"])
        assert "京东" in out and "微信" not in out


class TestParserCli:
    def test_help_lists_options(self):
        out = run(["desktop_parser.py", "--help"])
        for opt in ("--gap", "--bank", "--no-bank", "--layout", "--ocr-mode"):
            assert opt in out

    def test_missing_file_exits_cleanly(self):
        out = run(["desktop_parser.py", "definitely_not_here.png"], expect=1)
        assert "文件不存在" in out

    @pytest.mark.slow
    def test_parse_produces_outputs(self, tmp_path):
        out_dir = str(tmp_path / "o")
        src = os.path.join(ROOT, "tests", "data", "wechat_call.webp")
        out = run(["desktop_parser.py", src, "-o", out_dir, "--no-bank",
                   "--no-learn", "--ocr-mode", "fast"])
        assert "区域" in out
        for fn in ("desktop.json", "desktop_digest.txt", "desktop_som.png"):
            assert os.path.exists(os.path.join(out_dir, fn)), fn
        doc = json.load(open(os.path.join(out_dir, "desktop.json"), encoding="utf-8"))
        assert doc["image"]["width"] == 500

    @pytest.mark.slow
    def test_layout_flag_respected(self, tmp_path):
        src = os.path.join(ROOT, "tests", "data", "wechat_call.webp")
        doc_p = str(tmp_path / "o1")
        run(["desktop_parser.py", src, "-o", doc_p, "--no-bank", "--no-learn",
             "--ocr-mode", "fast", "--layout", "desktop"])
        d = json.load(open(os.path.join(doc_p, "desktop.json"), encoding="utf-8"))
        assert d["stats"]["layout"] == "desktop"


class TestCliInProcess:
    """进程内调用 main()，让覆盖率能看到 CLI 逻辑（子进程不计入父覆盖）。"""

    def _main(self, monkeypatch, argv):
        import iconbank
        monkeypatch.setattr(sys, "argv", ["iconbank.py"] + argv)
        iconbank.main()

    def test_add_ls_pending_label_variant_export(self, tmp_path, monkeypatch, capsys):
        bank = str(tmp_path / "b")
        a = make_icon(str(tmp_path / "a.png"), (200, 60, 60))
        b = make_icon(str(tmp_path / "b.png"), (60, 200, 60))

        self._main(monkeypatch, ["--bank", bank, "add", a, "京东", "--tag", "默认"])
        self._main(monkeypatch, ["--bank", bank, "variant", "京东", b, "--tag", "618"])
        self._main(monkeypatch, ["--bank", bank, "ls", "--name", "京东"])
        self._main(monkeypatch, ["--bank", bank, "stats"])
        out = capsys.readouterr().out
        assert "京东" in out

        from iconbank import IconBank
        bk = IconBank(bank)
        pk = bk.add_pending(cv2.imread(make_icon(str(tmp_path / "c.png"), (90, 90, 220))))
        self._main(monkeypatch, ["--bank", bank, "pending"])
        assert pk in capsys.readouterr().out
        self._main(monkeypatch, ["--bank", bank, "label", pk, "邮件"])
        self._main(monkeypatch, ["--bank", bank, "export", "--out",
                                 str(tmp_path / "d.json")])
        data = json.load(open(str(tmp_path / "d.json"), encoding="utf-8"))
        names = {v["name"] for v in data.values()}
        assert {"京东", "邮件"} <= names

    def test_bench_in_process(self, tmp_path, monkeypatch, capsys):
        bank = str(tmp_path / "b")
        self._main(monkeypatch, ["--bank", bank, "add",
                                 make_icon(str(tmp_path / "a.png")), "微信"])
        self._main(monkeypatch, ["--bank", bank, "bench", "--repeat", "5"])
        assert "单次查询" in capsys.readouterr().out

    def test_add_rejects_flat_image(self, tmp_path, monkeypatch):
        import numpy as np
        bank = str(tmp_path / "b")
        flat = str(tmp_path / "flat.png")
        cv2.imwrite(flat, np.full((64, 64, 3), 128, np.uint8))
        with pytest.raises(SystemExit) as exc:
            self._main(monkeypatch, ["--bank", bank, "add", flat, "空白"])
        assert "无法入库" in str(exc.value)
