# -*- coding: utf-8 -*-
"""性能预算。上限取实测值的 3-5 倍，避免 CI 机器波动导致假红。"""
import os
import time

import pytest

import desktop_parser as dp
import iconbank as ib
from conftest import DATA, distinct_icon

pytestmark = pytest.mark.perf


class TestBankPerf:
    @pytest.fixture(scope="class")
    def loaded(self, tmp_path_factory):
        root = str(tmp_path_factory.mktemp("perfbank") / "b")
        b = ib.IconBank(root)
        for i in range(50):
            b.add(distinct_icon(i % 5, 64), f"应用{i}", tags=["默认"])
        return ib.IconBank(root)

    def test_single_query_under_5ms(self, loaded):
        q = distinct_icon(2, 64)
        loaded.query(q)                                   # 预热
        t0 = time.perf_counter()
        for _ in range(20):
            loaded.query(q)
        per = (time.perf_counter() - t0) / 20 * 1000
        assert per < 5.0, f"单次查询 {per:.2f}ms"

    def test_ten_icons_under_100ms(self, loaded):
        q = distinct_icon(3, 64)
        loaded.query(q)
        t0 = time.perf_counter()
        for _ in range(10):
            loaded.query(q)
        total = (time.perf_counter() - t0) * 1000
        assert total < 100.0, f"10 个图标 {total:.1f}ms"

    def test_warm_load_under_200ms(self, loaded):
        """矩阵命中时不应解码全部 PNG。"""
        t0 = time.perf_counter()
        ib.IconBank(loaded.root)
        ms = (time.perf_counter() - t0) * 1000
        assert ms < 200.0, f"冷加载 {ms:.0f}ms"

    def test_add_ten_icons_under_3s(self, tmp_path):
        b = ib.IconBank(str(tmp_path / "b2"))
        t0 = time.perf_counter()
        for i in range(10):
            b.add(distinct_icon(i % 5, 64), f"x{i}")
        ms = (time.perf_counter() - t0) * 1000
        assert ms < 3000.0, f"入库 10 个 {ms:.0f}ms"


class TestParsePerf:
    @pytest.mark.slow
    def test_desktop_under_8s(self):
        t0 = time.perf_counter()
        dp.build(os.path.join(DATA, "desktop.png"), write_files=False,
                 bank_path=None, auto_bank=False, learn=False, ocr_mode="fast")
        ms = (time.perf_counter() - t0) * 1000
        assert ms < 8000.0, f"桌面解析 {ms:.0f}ms"

    @pytest.mark.slow
    def test_phone_under_8s(self):
        t0 = time.perf_counter()
        dp.build(os.path.join(DATA, "wechat_call.webp"), write_files=False,
                 bank_path=None, auto_bank=False, learn=False, ocr_mode="fast")
        ms = (time.perf_counter() - t0) * 1000
        assert ms < 8000.0, f"手机解析 {ms:.0f}ms"
