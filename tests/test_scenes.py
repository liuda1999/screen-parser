# -*- coding: utf-8 -*-
"""端到端场景验收：真实截图 → 区域 / 元素 / 文本 / 按钮。

这些是"验收测试"，断言的是产品级期望；改动算法后如果这里红了，
说明原有能力退化，必须确认是有意为之。
"""
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.scene]


def regions_by_label(doc):
    out = {}
    for r in doc["regions"]:
        out.setdefault(r["label"], []).append(r)
    return out


def texts_of(doc):
    return [e["text"] for e in doc["elements"] if e["type"] == "text"]


def els(doc, kind):
    return [e for e in doc["elements"] if e["type"] == kind]


# ---------------------------------------------------------------- 桌面
class TestDesktop:
    def test_layout_detected(self, scene_docs):
        assert scene_docs["desktop"]["stats"]["layout"] == "desktop"

    def test_two_regions(self, scene_docs):
        doc = scene_docs["desktop"]
        labels = [r["label"] for r in doc["regions"]]
        assert "任务栏" in labels
        assert any(l.startswith("桌面图标区") for l in labels), labels

    def test_six_taskbar_slots(self, scene_docs):
        doc = scene_docs["desktop"]
        slots = els(doc, "taskbar_app")
        assert len(slots) == 6

    def test_three_desktop_icons(self, scene_docs):
        doc = scene_docs["desktop"]
        icons = els(doc, "desktop_icon")
        assert len(icons) == 3
        assert all(i.get("name") for i in icons)

    def test_clock_text_present(self, scene_docs):
        doc = scene_docs["desktop"]
        assert any("07:05" in t for t in texts_of(doc))

    def test_icons_named_by_bank(self, desktop_with_bank):
        """5 个已知图标必须全部被图标库叫出名字。"""
        doc = desktop_with_bank
        named = {e["name"]: e.get("confidence") for e in els(doc, "taskbar_app")
                 if e.get("name")}
        for expect in ["浏览器", "聊天", "音乐", "相机", "终端"]:
            assert expect in named, f"{expect} 未被识别，实际 {list(named)}"
        for name, conf in named.items():
            assert conf >= 0.82, f"{name} 置信度过低 {conf}"

    def test_unknown_app_stays_unnamed(self, desktop_with_bank):
        """库外那个图标不该被强行起名。"""
        unnamed = [e for e in els(desktop_with_bank, "taskbar_app") if not e.get("name")]
        assert len(unnamed) == 1
        assert unnamed[0]["confidence"] < 0.82


# ---------------------------------------------------------------- 无标签桌面
class TestNolabelPhone:
    def test_many_icons_detected(self, scene_docs):
        n = len(els(scene_docs["nolabel"], "app_icon"))
        assert n >= 20, f"只检出 {n} 个图标"

    def test_icons_have_no_fake_names(self, scene_docs):
        """没有文字标签时，不能凭空给出名字。"""
        for e in els(scene_docs["nolabel"], "app_icon"):
            assert not e.get("name")


# ---------------------------------------------------------------- iOS 设置列表
class TestSettingsList:
    def test_three_regions(self, scene_docs):
        labels = [r["label"] for r in scene_docs["settings"]["regions"]]
        assert labels == ["状态栏", "标题栏", "列表"], labels

    def test_title_is_settings(self, scene_docs):
        doc = scene_docs["settings"]
        t = regions_by_label(doc)["标题栏"][0]
        names = [e["text"] for e in doc["elements"] if e["region"] == t["id"]]
        assert names == ["设置"]

    def test_fifteen_rows(self, scene_docs):
        rows = els(scene_docs["settings"], "list_row")
        assert len(rows) == 15, f"实际 {len(rows)} 行"

    @pytest.mark.parametrize("expect", [
        "墙纸", "待机显示", "Siri与搜索", "面容ID与密码", "SOS紧急联络",
        "暴露通知", "电池", "隐私与安全性", "App Store", "钱包与Apple Pay",
        "密码", "邮件", "通讯录", "日历", "备忘录",
    ])
    def test_row_names_correct(self, scene_docs, expect):
        names = [r["name"] for r in els(scene_docs["settings"], "list_row")]
        assert expect in names, f"缺少「{expect}」"

    def test_every_row_has_icon(self, scene_docs):
        rows = els(scene_docs["settings"], "list_row")
        missing = [r["name"] for r in rows if not r.get("icon_bbox")]
        assert not missing, f"这些行缺图标: {missing}"

    def test_three_groups(self, scene_docs):
        reg = regions_by_label(scene_docs["settings"])["列表"][0]
        assert len(reg["groups"]) == 3
        assert reg["groups"][0]["rows"][0] == "墙纸"
        assert reg["groups"][2]["rows"][-1] == "备忘录"

    def test_icon_belongs_to_row_band(self, scene_docs):
        """图标框应与该行标题垂直重叠。"""
        for r in els(scene_docs["settings"], "list_row"):
            ib, tb = r.get("icon_bbox"), r["title_bbox"]
            if not ib:
                continue
            cy_icon = (ib[1] + ib[3]) / 2
            assert tb[1] - 20 <= cy_icon <= tb[3] + 20, f"{r['name']} 图标与标题错位"


# ---------------------------------------------------------------- 通话页
class TestCallScreen:
    def test_layout_is_phone(self, scene_docs):
        assert scene_docs["call"]["stats"]["layout"] == "phone"

    def test_three_regions(self, scene_docs):
        labels = [r["label"] for r in scene_docs["call"]["regions"]]
        assert labels == ["状态栏", "卡片", "应用信息"], labels

    def test_two_buttons_with_colors(self, scene_docs):
        btns = els(scene_docs["call"], "button")
        assert len(btns) == 2, f"期望 2 个按钮，实际 {len(btns)}"
        assert {b["color"] for b in btns} == {"红", "绿"}

    def test_buttons_inside_card(self, scene_docs):
        doc = scene_docs["call"]
        card = regions_by_label(doc)["卡片"][0]
        for b in els(doc, "button"):
            assert b["region"] == card["id"]

    @pytest.mark.parametrize("expect", [
        "20:22", "好久不见", "邀请你进行语音通话", "微信", "Version 8.0.9",
    ])
    def test_key_texts_present(self, scene_docs, expect):
        joined = " ".join(texts_of(scene_docs["call"]))
        assert expect in joined, f"缺少文本「{expect}」，实际: {texts_of(scene_docs['call'])}"

    def test_status_bar_is_thin(self, scene_docs):
        reg = regions_by_label(scene_docs["call"])["状态栏"][0]
        h = scene_docs["call"]["image"]["height"]
        assert (reg["bbox"][3] - reg["bbox"][1]) <= 0.15 * h

    def test_app_info_has_icon(self, scene_docs):
        reg = regions_by_label(scene_docs["call"])["应用信息"][0]
        icons = [e for e in scene_docs["call"]["elements"]
                 if e["region"] == reg["id"] and e["type"] == "app_icon"]
        assert len(icons) == 1


# ---------------------------------------------------------------- 杂乱桌面（已知缺陷）
class TestMessyHome:
    """
    这一类还没做好（见 README 8.1）。这里锁定"已经做到的部分"，
    避免后续改动把它弄坏；同时用 xfail 标记未完成项，跑测试时不会掩盖问题。
    """

    def test_text_layer_is_complete(self, scene_docs):
        doc = scene_docs["home"]
        assert doc["stats"]["ocr_texts"] >= 20
        # 名字可能已被绑定到图标上，所以文本 + 图标名 + 角标 都算
        joined = " ".join(
            texts_of(doc)
            + [e.get("name") or "" for e in els(doc, "app_icon")]
            + [e.get("badge") or "" for e in els(doc, "app_icon")])
        for expect in ["Authenticator", "游戏空间", "WorkBuddy", "豆包", "DeepSeek", "图库"]:
            assert expect in joined, f"缺少「{expect}」"

    def test_badges_not_used_as_names(self, scene_docs):
        """角标（99+ / 12.12 / 69）不能变成图标名字。"""
        for e in els(scene_docs["home"], "app_icon"):
            assert e.get("name") not in ("99+", "99", "12.12", "69", "+66")

    def test_dock_not_detected_yet(self, scene_docs):
        """已知缺陷：底部 4 个图标未独立成区。"""
        labels = [r["label"] for r in scene_docs["home"]["regions"]]
        assert "底部栏" not in labels, "如果这里通过了，说明底部区已实现，请更新文档与用例"

    @pytest.mark.xfail(reason="首页文件夹分组未实现（README 8.1），等视觉或无障碍树方案", strict=True)
    def test_folder_groups_as_regions(self, scene_docs):
        labels = [r["label"] for r in scene_docs["home"]["regions"]]
        assert labels.count("分组") >= 4

    @pytest.mark.xfail(reason="首页图标框按文字宽度推算，尺寸偏小", strict=True)
    def test_tiles_are_full_size(self, scene_docs):
        icons = els(scene_docs["home"], "app_icon")
        big = [e for e in icons if (e["bbox"][2] - e["bbox"][0]) > 100]
        assert len(big) >= 15
