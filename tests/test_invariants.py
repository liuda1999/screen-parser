# -*- coding: utf-8 -*-
"""输出契约的不变量：坐标合法、引用完整、统计自洽、可序列化、可复现。"""
import copy
import json
from datetime import datetime

import pytest

pytestmark = pytest.mark.slow

KNOWN_TYPES = {"text", "desktop_icon", "taskbar_app", "app_icon", "list_row", "button"}


def all_docs(scene_docs):
    return list(scene_docs.items())


class TestGeometryInvariants:
    def test_bbox_is_ints_and_ordered(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            w, h = doc["image"]["width"], doc["image"]["height"]
            for e in doc["elements"]:
                b = e["bbox"]
                assert len(b) == 4, f"{name}/{e['id']} bbox 长度错"
                assert all(isinstance(v, int) for v in b), f"{name}/{e['id']} 非整数"
                assert b[0] < b[2] and b[1] < b[3], f"{name}/{e['id']} 坐标反了 {b}"
                assert 0 <= b[0] and 0 <= b[1], f"{name}/{e['id']} 负坐标 {b}"
                assert b[2] <= w and b[3] <= h, f"{name}/{e['id']} 越界 {b} vs {w}x{h}"

    def test_region_bbox_inside_image(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            w, h = doc["image"]["width"], doc["image"]["height"]
            for r in doc["regions"]:
                b = r["bbox"]
                assert b[0] < b[2] and b[1] < b[3], f"{name}/{r['id']} 空区域 {b}"
                assert b[2] <= w and b[3] <= h, f"{name}/{r['id']} 越界 {b}"

    def test_sub_bboxes_inside_element(self, scene_docs):
        """icon_bbox / title_bbox / label_bbox 不应严重超出元素自身范围。"""
        for name, doc in all_docs(scene_docs):
            for e in doc["elements"]:
                eb = e["bbox"]
                for key in ("icon_bbox", "title_bbox", "label_bbox"):
                    sb = e.get(key)
                    if not sb:
                        continue
                    assert sb[0] < sb[2] and sb[1] < sb[3], f"{name}/{e['id']}.{key} 非法"
                    tol = 8
                    assert sb[0] >= eb[0] - tol and sb[2] <= eb[2] + tol or key == "icon_bbox", \
                        f"{name}/{e['id']}.{key} 超出元素框"


class TestReferenceIntegrity:
    def test_ids_unique(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            eids = [e["id"] for e in doc["elements"]]
            rids = [r["id"] for r in doc["regions"]]
            assert len(eids) == len(set(eids)), f"{name} 元素 id 重复"
            assert len(rids) == len(set(rids)), f"{name} 区域 id 重复"

    def test_region_elements_exist(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            by_id = {e["id"] for e in doc["elements"]}
            for r in doc["regions"]:
                for eid in r["elements"]:
                    assert eid in by_id, f"{name}/{r['id']} 引用了不存在的 {eid}"

    def test_element_region_exists(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            rid = {r["id"] for r in doc["regions"]}
            for e in doc["elements"]:
                assert e["region"] in rid, f"{name}/{e['id']} 指向不存在的区域"

    def test_bidirectional_consistency(self, scene_docs):
        """region.elements 与 element.region 必须互为镜像。"""
        for name, doc in all_docs(scene_docs):
            for r in doc["regions"]:
                members = {e["id"] for e in doc["elements"] if e["region"] == r["id"]}
                assert set(r["elements"]) == members, f"{name}/{r['id']} 成员不一致"

    def test_element_types_known(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            for e in doc["elements"]:
                assert e["type"] in KNOWN_TYPES, f"{name}/{e['id']} 未知类型 {e['type']}"

    def test_required_fields_by_type(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            for e in doc["elements"]:
                t = e["type"]
                if t == "text":
                    assert e.get("text"), f"{name}/{e['id']} 空文本"
                    assert 0.0 <= e["score"] <= 1.0
                elif t == "list_row":
                    assert e.get("name"), f"{name}/{e['id']} 列表行无标题"
                elif t == "button":
                    assert e.get("color"), f"{name}/{e['id']} 按钮无颜色"
                elif t == "app_icon":
                    assert "name" in e


class TestStats:
    def test_counts_match(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            s = doc["stats"]
            assert s["regions"] == len(doc["regions"])
            assert s["elements"] == len(doc["elements"])
            assert s["timing_ms"]["total"] >= 0
            assert s["timing_ms"]["detect"] + s["timing_ms"]["ocr"] <= \
                s["timing_ms"]["total"] + 5

    def test_layout_value(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            assert doc["stats"]["layout"] in ("phone", "desktop")


class TestTimeStamps:
    def test_image_timestamps_parse(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            for key in ("captured_at", "extracted_at"):
                v = doc["image"].get(key)
                assert v, f"{name} 缺 {key}"
                datetime.fromisoformat(v)          # 解析失败会抛异常

    def test_extracted_at_has_timezone(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            assert doc["image"]["extracted_at"].count("+") == 1 or \
                doc["image"]["extracted_at"].endswith("Z")


class TestSerialization:
    def test_json_roundtrip(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            payload = json.dumps(doc, ensure_ascii=False)
            back = json.loads(payload)
            assert back == doc, f"{name} 序列化后不一致"

    def test_no_numpy_types(self, scene_docs):
        for name, doc in all_docs(scene_docs):
            for e in doc["elements"]:
                for k, v in e.items():
                    assert not type(v).__module__.startswith("numpy"), \
                        f"{name}/{e['id']}.{k} 是 numpy 类型 {type(v)}"


class TestDeterminism:
    def test_same_input_same_output(self, scene_docs):
        import desktop_parser as dp
        from conftest import DATA
        import os

        doc1 = copy.deepcopy(scene_docs["call"])
        doc2 = dp.build(os.path.join(DATA, "wechat_call.webp"),
                        write_files=False, bank_path=None, auto_bank=False,
                        learn=False, ocr_mode="fast")
        for d in (doc1, doc2):
            d["image"].pop("extracted_at", None)
            d["stats"].pop("extracted_at", None)
            d["stats"].pop("timing_ms", None)
        assert doc1["elements"] == doc2["elements"]
        assert [r["bbox"] for r in doc1["regions"]] == [r["bbox"] for r in doc2["regions"]]
