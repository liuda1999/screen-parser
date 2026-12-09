# -*- coding: utf-8 -*-
"""图标库：增删改查、变体、多标签、时间戳、向量索引、迁移、幂等。"""
import json
import os

import cv2

import numpy as np
import pytest

import iconbank as ib
from conftest import distinct_icon


@pytest.fixture
def bank(tmp_path):
    return ib.IconBank(str(tmp_path / "bank"))


NAMES = ["浏览器", "聊天", "音乐", "相机", "终端"]


# ---------------------------------------------------------------- 基础增查
class TestAddQuery:
    def test_add_creates_entry_and_files(self, bank):
        key = bank.add(distinct_icon(0), NAMES[0])
        assert key and len(key) == 12
        assert bank.stats()["entries"] == 1
        e = bank.index["entries"][0]
        assert e["name"] == NAMES[0]
        assert len(e["variants"]) == 1
        p = os.path.join(bank.root, e["variants"][0]["file"])
        assert os.path.exists(p)

    def test_index_json_is_valid_and_utf8(self, bank):
        bank.add(distinct_icon(0), "微信")
        with open(bank.index_path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["entries"][0]["name"] == "微信"

    def test_query_returns_own_name(self, bank):
        for i, n in enumerate(NAMES):
            bank.add(distinct_icon(i), n)
        for i, n in enumerate(NAMES):
            name, score, key = bank.query(distinct_icon(i))
            assert name == n, f"{n} 被认成了 {name}"
            assert score >= bank.threshold

    def test_unknown_returns_none_with_best(self, tmp_path):
        b = ib.IconBank(str(tmp_path / "b2"))
        b.add(distinct_icon(0), "浏览器")
        name, score, key = b.query(distinct_icon(4))
        assert name is None
        assert 0.0 <= score < b.threshold

    def test_threshold_boundary(self, bank):
        bank.add(distinct_icon(0), "浏览器")
        bank.threshold = 1.01                    # 不可能达到
        name, score, _ = bank.query(distinct_icon(0))
        assert name is None and score > 0.9

    def test_query_accepts_tight_crop_and_bgra(self, bank):
        """截图里常见：已裁好、无透明通道的 BGR 图块（真缩放而来）。"""
        bank.add(distinct_icon(1, 64), "聊天")
        src = distinct_icon(1, 64)[:, :, :3].copy()
        bgr = cv2.resize(src, (32, 32), interpolation=cv2.INTER_AREA)
        name, score, _ = bank.query(bgr)
        assert name == "聊天" and score >= bank.threshold

    @pytest.mark.parametrize("side", [48, 32, 24, 20])
    def test_scale_robust(self, bank, side):
        """同一图标真缩放到不同边长，都应稳定命中（DPI 150% 场景）。"""
        bank.add(distinct_icon(1, 64), "聊天")
        src = distinct_icon(1, 64)[:, :, :3].copy()
        q = cv2.resize(src, (side, side), interpolation=cv2.INTER_AREA)
        name, score, _ = bank.query(q)
        assert name == "聊天", f"{side}px 未命中，score={score:.3f}"
        assert score >= bank.threshold

    def test_empty_bank_query(self, bank):
        name, score, key = bank.query(distinct_icon(0))
        assert name is None and score == 0.0 and key is None


# ---------------------------------------------------------------- 同图异名
class TestAliases:
    def test_same_glyph_two_names_single_entry(self, bank):
        k1 = bank.add(distinct_icon(0), "浏览器")
        k2 = bank.add(distinct_icon(0), "Chrome")
        assert k1 == k2
        assert bank.stats()["entries"] == 1
        e = bank.index["entries"][0]
        assert e["name"] == "浏览器"             # 首名保留
        assert "Chrome" in e["aliases"]

    def test_alias_not_duplicated(self, bank):
        k = bank.add(distinct_icon(0), "浏览器")
        bank.add(distinct_icon(0), "Chrome")
        bank.add(distinct_icon(0), "Chrome")
        e = next(x for x in bank.index["entries"] if x["key"] == k)
        assert e["aliases"].count("Chrome") == 1


# ---------------------------------------------------------------- 变体
class TestVariants:
    def test_add_variant_appends(self, bank):
        k = bank.add(distinct_icon(0), "京东", tags=["默认"])
        got = bank.add_variant(k, distinct_icon(1), tags=["618", "促销"])
        assert got is not None
        e = bank.index["entries"][0]
        assert len(e["variants"]) == 2
        assert e["variants"][1]["tags"] == ["618", "促销"]

    def test_all_variants_match_same_name(self, bank):
        k = bank.add(distinct_icon(0), "京东", tags=["默认"])
        bank.add_variant(k, distinct_icon(1), tags=["618"])
        for i in (0, 1):
            name, score, _ = bank.query(distinct_icon(i))
            assert name == "京东"
            assert score >= bank.threshold

    def test_duplicate_variant_rejected(self, bank):
        k = bank.add(distinct_icon(0), "京东")
        assert bank.add_variant(k, distinct_icon(0)) is None
        assert len(bank.index["entries"][0]["variants"]) == 1

    def test_max_variants_evicts_oldest(self, bank):
        k = bank.add(distinct_icon(0), "京东")
        added = 0
        for i in range(1, 9):
            if bank.add_variant(k, distinct_icon(i)):
                added += 1
        e = bank.index["entries"][0]
        assert len(e["variants"]) <= ib.MAX_VARIANTS
        assert added >= 1
        # 早期变体文件应被清理
        files = [v["file"] for v in e["variants"]]
        on_disk = [f for f in os.listdir(bank.icons_dir)]
        assert len(on_disk) == len(files)

    def test_variant_on_missing_key(self, bank):
        assert bank.add_variant("deadbeef0000", distinct_icon(0)) is None


# ---------------------------------------------------------------- 记忆与命中
class TestRemember:
    def test_remember_new_then_hits(self, bank):
        k1 = bank.remember(distinct_icon(0), "微信", source="scan")
        assert k1 and bank.stats()["entries"] == 1
        k2 = bank.remember(distinct_icon(0), "微信", source="scan")
        assert k2 == k1
        e = bank.index["entries"][0]
        assert e["hits"] == 1
        assert bank.stats()["entries"] == 1

    def test_remember_empty_name_ignored(self, bank):
        assert bank.remember(distinct_icon(0), "") is None
        assert bank.stats()["entries"] == 0

    def test_remember_updates_last_seen(self, bank):
        bank.remember(distinct_icon(0), "微信")
        e = bank.index["entries"][0]
        assert e.get("last_seen")


# ---------------------------------------------------------------- 待确认队列
class TestPending:
    def test_pending_dedup_and_count(self, bank):
        p1 = bank.add_pending(distinct_icon(3))
        p2 = bank.add_pending(distinct_icon(3))
        assert p1 == p2
        assert bank.stats()["pending"] == 1
        assert bank.index["pending"][0]["count"] == 2

    def test_label_pending_becomes_entry(self, bank):
        pk = bank.add_pending(distinct_icon(3))
        bank.label_pending(pk, "邮件")
        assert bank.stats()["pending"] == 0
        assert bank.stats()["entries"] == 1
        name, _, _ = bank.query(distinct_icon(3))
        assert name == "邮件"

    def test_label_pending_missing_key(self, bank):
        with pytest.raises(KeyError):
            bank.label_pending("nope00000000", "x")


# ---------------------------------------------------------------- 元数据
class TestMetadata:
    def test_category_and_labels_auto(self, bank):
        bank.add(distinct_icon(0), "预算表.xlsx")
        e = bank.index["entries"][0]
        assert e["category"] == "表格"
        assert "xlsx" in e["labels"]

    def test_label_meta_timestamps(self, bank):
        bank.add(distinct_icon(0), "京东")
        e = bank.index["entries"][0]
        assert set(e["label_meta"]) == set(e["labels"])
        for v in e["label_meta"].values():
            assert len(v) >= 10

    def test_created_updated_present(self, bank):
        bank.add(distinct_icon(0), "京东")
        e = bank.index["entries"][0]
        for f in ("created", "updated", "last_seen"):
            assert e.get(f), f

    def test_explicit_category_overrides(self, bank):
        bank.add(distinct_icon(0), "某程序", category="自定义")
        assert bank.index["entries"][0]["category"] == "自定义"

    def test_lookup_returns_full_record(self, bank):
        k = bank.add(distinct_icon(0), "京东", tags=["默认"])
        bank.add_variant(k, distinct_icon(1), tags=["618"])
        r = bank.lookup(distinct_icon(1))
        assert r["name"] == "京东"
        assert r["category"] == "购物电商"
        assert r["variant_tags"] == ["618"]
        assert 0 < r["score"] <= 1.0

    def test_lookup_miss(self, bank):
        bank.add(distinct_icon(0), "京东")
        assert bank.lookup(distinct_icon(4)) is None


# ---------------------------------------------------------------- 导出与统计
class TestExport:
    def test_export_dict_shape(self, bank):
        bank.add(distinct_icon(0), "京东")
        d = bank.export_dict()
        assert len(d) == 1
        rec = next(iter(d.values()))
        for f in ("name", "category", "labels", "label_meta", "created",
                  "updated", "last_seen", "variants", "variant_tags"):
            assert f in rec, f

    def test_export_to_file(self, bank, tmp_path):
        bank.add(distinct_icon(0), "京东")
        p = str(tmp_path / "dict.json")
        bank.export_dict(p)
        data = json.load(open(p, encoding="utf-8"))
        assert len(data) == 1

    def test_stats_consistency(self, bank):
        k = bank.add(distinct_icon(0), "京东")
        bank.add_variant(k, distinct_icon(1))
        bank.add(distinct_icon(2), "微信")
        s = bank.stats()
        assert s["entries"] == 2
        assert s["variants"] == 3
        assert s["names"] == 2


# ---------------------------------------------------------------- 向量索引
class TestVectorIndex:
    def test_vectors_file_written(self, bank):
        bank.add(distinct_icon(0), "浏览器")
        assert os.path.exists(bank._vecs_path)
        assert os.path.exists(bank._vecmap_path)

    def test_reload_uses_matrix_without_rebuild(self, bank):
        for i in range(3):
            bank.add(distinct_icon(i), NAMES[i])
        # 新实例：应走 mmap 载入，不再解码全部 PNG
        b2 = ib.IconBank(bank.root)
        assert b2._vecs is not None
        assert b2._vec_dirty is False
        assert b2._vecs.shape[0] >= 3

    def test_matrix_rows_match_map(self, bank):
        for i in range(4):
            bank.add(distinct_icon(i), NAMES[i])
        b2 = ib.IconBank(bank.root)
        assert b2._vecs.shape[0] == len(b2._vec_rows)
        assert b2._vecs.shape[1] == ib.VEC_DIM

    def test_query_after_reload(self, bank):
        for i in range(3):
            bank.add(distinct_icon(i), NAMES[i])
        b2 = ib.IconBank(bank.root)
        assert b2.query(distinct_icon(1))[0] == NAMES[1]

    def test_stale_matrix_detected(self, bank):
        bank.add(distinct_icon(0), "浏览器")
        # 索引比矩阵新 → 应重算
        os.utime(bank._vecs_path, (0, 0))
        b2 = ib.IconBank(bank.root)
        assert b2._vecs.shape[0] == 1


# ---------------------------------------------------------------- 幂等与迁移
class TestIdempotentAndMigration:
    def test_pack_roundtrip_is_effectively_idempotent(self, bank):
        """
        入库图再加载后：掩码完全一致、相似度为 1，
        差异只出现在"原始 alpha 在 (0,32] 之间"的抗锯齿毛边上（有界 ≤32）。
        """
        from iconbank import _pack, prep_full
        img, mask = prep_full(distinct_icon(0))
        p = os.path.join(str(bank.root), "roundtrip.png")
        ib.imwrite_u(p, _pack(img, mask))
        img2, mask2 = prep_full(ib.imread_u(p))

        assert int(mask.sum()) == int(mask2.sum())
        assert ib.score_pair(img2, img, mask) > 0.999

        diff = np.abs(img.astype(int) - img2.astype(int)).max(axis=2)
        assert int(diff.max()) <= 32
        # 只有毛边会变，不能是整片差异
        assert float((diff > 0).mean()) < 0.03

    def test_legacy_index_migrated(self, tmp_path):
        root = str(tmp_path / "legacy")
        os.makedirs(os.path.join(root, "icons"))
        old = {
            "version": 1,
            "entries": [{
                "key": "abcdef123456", "name": "微信", "source": "bootstrap",
                "variants": ["icons/abcdef123456_0.png"],
                "hits": 0, "created": "2026-01-01 00:00:00",
            }],
            "pending": [],
        }
        img, mask = ib.prep_full(distinct_icon(0))
        ib.imwrite_u(os.path.join(root, "icons/abcdef123456_0.png"), ib._pack(img, mask))
        json.dump(old, open(os.path.join(root, "index.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)

        b = ib.IconBank(root)
        e = b.index["entries"][0]
        assert isinstance(e["variants"][0], dict)
        assert e["variants"][0]["tags"] == ["默认"]
        assert e["category"] == "通讯社交"        # 规则回填
        assert e["aliases"] == []
        # 迁移结果应落盘
        on_disk = json.load(open(os.path.join(root, "index.json"), encoding="utf-8"))
        assert isinstance(on_disk["entries"][0]["variants"][0], dict)

    def test_uncategorized_recomputed(self, bank):
        bank.add(distinct_icon(0), "京东", category="未分类")
        b2 = ib.IconBank(bank.root)
        assert b2.index["entries"][0]["category"] == "购物电商"
