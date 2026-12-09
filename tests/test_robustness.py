# -*- coding: utf-8 -*-
"""异常输入与边界：灰度、透明通道、极小图、坏文件、中文路径、空/损坏库。"""
import json
import os

import cv2
import numpy as np
import pytest

import desktop_parser as dp
import iconbank as ib
from conftest import DATA, icon_array


class TestImageVariants:
    @pytest.mark.slow
    def test_grayscale_image(self, tmp_path):
        g = np.full((900, 500), 40, np.uint8)
        g[200:320, 100:400] = 220
        p = str(tmp_path / "gray.png")
        assert dp.imwrite_unicode(p, g)
        doc = dp.build(p, write_files=False, auto_bank=False, learn=False,
                       ocr_mode="fast")
        assert doc["image"]["width"] == 500

    @pytest.mark.slow
    def test_four_channel_image(self, tmp_path):
        rgba = np.zeros((900, 500, 4), np.uint8)
        rgba[..., :3] = 200
        rgba[..., 3] = 255
        p = str(tmp_path / "rgba.png")
        assert dp.imwrite_unicode(p, rgba)
        doc = dp.build(p, write_files=False, auto_bank=False, learn=False,
                       ocr_mode="fast")
        assert doc["image"]["width"] == 500          # 空白图无内容，0 区域是合理的
        assert doc["stats"]["elements"] == 0

    @pytest.mark.slow
    def test_tiny_image_does_not_crash(self, tmp_path):
        p = str(tmp_path / "tiny.png")
        dp.imwrite_unicode(p, np.full((12, 12, 3), 128, np.uint8))
        doc = dp.build(p, write_files=False, auto_bank=False, learn=False,
                       ocr_mode="fast")
        assert doc["image"]["width"] == 12
        assert isinstance(doc["regions"], list)

    @pytest.mark.slow
    def test_extreme_aspect(self, tmp_path):
        p = str(tmp_path / "wide.png")
        dp.imwrite_unicode(p, np.full((60, 3000, 3), 200, np.uint8))
        doc = dp.build(p, write_files=False, auto_bank=False, learn=False,
                       ocr_mode="fast")
        assert doc["image"]["height"] == 60


class TestBadFiles:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError):
            dp.build(str(tmp_path / "nope.png"), write_files=False,
                     auto_bank=False, learn=False, ocr_mode="fast")

    def test_corrupted_file_returns_none(self, tmp_path):
        p = str(tmp_path / "broken.png")
        with open(p, "wb") as f:
            f.write(b"not an image at all")
        assert dp.imread_unicode(p) is None
        assert ib.imread_u(p) is None

    def test_empty_file(self, tmp_path):
        p = str(tmp_path / "empty.png")
        open(p, "wb").close()
        assert ib.imread_u(p) is None

    def test_chinese_filename(self, tmp_path):
        p = str(tmp_path / "我的 截图（测试）.png")
        assert dp.imwrite_unicode(p, np.full((40, 40, 3), 200, np.uint8))
        assert dp.imread_unicode(p) is not None


class TestBankEdgeCases:
    def test_missing_bank_dir_is_created(self, tmp_path):
        root = str(tmp_path / "not_yet")
        b = ib.IconBank(root)
        assert os.path.isdir(root)
        assert b.stats()["entries"] == 0

    def test_corrupt_index_raises_clearly(self, tmp_path):
        root = str(tmp_path / "badbank")
        os.makedirs(root)
        with open(os.path.join(root, "index.json"), "w", encoding="utf-8") as f:
            f.write("{ this is not json")
        with pytest.raises(json.JSONDecodeError):
            ib.IconBank(root)

    def test_index_without_vectors_rebuilds(self, tmp_path):
        root = str(tmp_path / "novec")
        b = ib.IconBank(root)
        b.add(icon_array(64), "微信")
        os.remove(b._vecs_path)
        b2 = ib.IconBank(root)
        assert b2._vecs.shape[0] == 1
        assert b2.query(icon_array(64))[0] == "微信"

    def test_empty_patch_rejected(self, bank=None):
        b = ib.IconBank.__new__(ib.IconBank)      # 不初始化，仅测函数
        assert ib.prep_full(np.zeros((0, 0, 3), np.uint8)) is None

    def test_query_on_empty_corrupt_patch(self, tmp_path):
        b = ib.IconBank(str(tmp_path / "b"))
        b.add(icon_array(64), "微信")
        assert b.query(np.zeros((4, 4, 3), np.uint8))[0] is None


class TestOptionCombinations:
    @pytest.mark.slow
    def test_no_bank_flag(self, tmp_path):
        doc = dp.build(os.path.join(DATA, "desktop.png"),
                       out_dir=str(tmp_path / "o"), bank_path=None,
                       auto_bank=False, write_files=True, learn=False,
                       ocr_mode="fast")
        assert doc["stats"].get("iconbank") is None
        assert os.path.exists(os.path.join(str(tmp_path / "o"), "desktop.json"))

    @pytest.mark.slow
    def test_write_files_produces_three_outputs(self, tmp_path):
        out = str(tmp_path / "o")
        dp.build(os.path.join(DATA, "wechat_call.webp"), out_dir=out,
                 bank_path=None, auto_bank=False, learn=False, ocr_mode="fast")
        for fn in ("desktop.json", "desktop_digest.txt", "desktop_som.png"):
            assert os.path.exists(os.path.join(out, fn)), fn

    @pytest.mark.slow
    def test_force_layout_overrides_detection(self, tmp_path):
        doc = dp.build(os.path.join(DATA, "wechat_call.webp"),
                       write_files=False, auto_bank=False, learn=False,
                       ocr_mode="fast", force_layout="desktop")
        assert doc["stats"]["layout"] == "desktop"

    @pytest.mark.slow
    def test_learn_queues_unknown_icons(self, tmp_path):
        """空库上 learn=True：认不出的图标应进"待确认"，而不是凭空造条目。"""
        root = str(tmp_path / "learnbank")
        dp.build(os.path.join(DATA, "desktop.png"), write_files=False,
                 bank_path=root, auto_bank=False, learn=True, ocr_mode="fast")
        b = ib.IconBank(root)
        assert b.stats()["entries"] == 0
        assert b.stats()["pending"] >= 1

    def test_learn_counts_hits_on_known_icons(self, tmp_path):
        """库里已有的图标，learn=True 应累计命中次数。"""
        import shutil
        root = str(tmp_path / "hitsbank")
        shutil.copytree(os.path.join(DATA, "fixture_bank"), root)
        before = sum(int(e.get("hits", 0)) for e in ib.IconBank(root).index["entries"])
        dp.build(os.path.join(DATA, "desktop.png"), write_files=False,
                 bank_path=root, auto_bank=False, learn=True, ocr_mode="fast")
        after = sum(int(e.get("hits", 0)) for e in ib.IconBank(root).index["entries"])
        assert after > before

    @pytest.mark.slow
    def test_no_learn_keeps_bank_untouched(self, tmp_path):
        root = str(tmp_path / "quietbank")
        dp.build(os.path.join(DATA, "desktop.png"), write_files=False,
                 bank_path=root, auto_bank=False, learn=False, ocr_mode="fast")
        b = ib.IconBank(root)
        assert b.stats()["entries"] == 0
