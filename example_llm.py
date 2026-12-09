# -*- coding: utf-8 -*-
"""
example_llm.py —— 把解析结果喂给大模型的最小示例。

流程：截图 → desktop_parser.parse() → 紧凑文本 digest + 标注图 → 调模型

运行：
    set DASHSCOPE_API_KEY=sk-xxx          # 或任何 OpenAI 兼容服务
    python example_llm.py shot.png

说明：模型只读文本 digest 就能回答大部分问题（有几列图标、任务栏有什么、
窗口打开的是哪个目录）。需要模型"看图"时，再把 samples/desktop_som.png
一起传进去，编号能和 E1/E2 对上。
"""
import base64
import os
import sys

from desktop_parser import parse, to_digest

SYSTEM = """你是桌面截图分析助手。用户会给你一份从截图解析出的结构化元素表。
每个元素有 id、类型、bbox(x1,y1,x2,y2) 和名称/文本。
区域(region)是对屏幕的功能划分，例如任务栏、窗口、桌面图标区。
只依据给出的元素回答，不要臆测没有列出的内容。"""


def ask_both(image_path):
    """文本 digest + 标注图，双通道。"""
    doc = parse(image_path)
    digest = to_digest(doc)

    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    model = os.environ.get("MODEL", "qwen-vl-max")

    b64 = base64.b64encode(open(image_path, "rb").read()).decode()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text":
                    "下面是这张桌面截图解析出的元素表：\n\n" + digest +
                    "\n\n请回答：桌面上有哪些文件？哪些是表格类文件？"},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]},
        ],
    )
    print(resp.choices[0].message.content)


def ask_text_only(image_path):
    """纯文本通道：不给图，只给结构。适合不支持视觉的模型，token 也省。"""
    doc = parse(image_path)
    digest = to_digest(doc)

    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    resp = client.chat.completions.create(
        model=os.environ.get("MODEL_TEXT", "qwen-plus"),
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content":
                "下面是这张桌面截图解析出的元素表：\n\n" + digest +
                "\n\n请回答：桌面上有哪些文件？哪些是表格类文件？"},
        ],
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("用法: python example_llm.py shot.png")
    doc = parse(sys.argv[1])
    s = doc["stats"]
    print(f"[本地解析] 区域 {s['regions']} 个 / 元素 {s['elements']} 个 "
          f"/ 耗时 {s['timing_ms']['total']} ms\n")
    print(to_digest(doc))
    print("-" * 60)
    if os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        ask_text_only(sys.argv[1])
    else:
        print("（未设置 API Key，只展示本地解析结果。设好 key 后会自动调用模型。）")
