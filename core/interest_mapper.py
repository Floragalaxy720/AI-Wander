from openai import OpenAI
import os
import json
import random
import re

from core.semantic_filter import get_candidate_nodes


def recommend_start_node(user_input, node_names):
    """
    两阶段起点选择：
    1. 语义筛选：从100个节点中用关键词重叠找出 Top-8 候选
    2. LLM精选：让 GPT 只在这8个候选中选最合适的起点

    好处：GPT 不再在全图自由联想，语义漂移问题解决。
    """

    # 第一阶段：语义筛选候选节点
    candidates = get_candidate_nodes(user_input, top_k=8)

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )

    candidate_list = "\n".join(candidates)

    prompt = f"""用户输入：
{user_input}

以下是与用户输入最相关的候选知识节点（必须从中选择一个）：

{candidate_list}

规则：
- 只能选择上方列表中的原始节点名称，一字不差
- 选择与用户输入语义最接近的节点
- 只输出 JSON，不输出任何其他文字

{{"start_node": "从上方列表中选择的节点名称"}}"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "你是严格的JSON输出机器。只输出合法JSON，不输出任何其他内容。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        content = response.choices[0].message.content
        print(f"RAW GPT OUTPUT: {repr(content)}")

        return extract_and_validate(content, candidates, node_names)

    except Exception as e:
        print(f"LLM 调用失败：{e}")
        return candidates[0] if candidates else random.choice(node_names)


def extract_and_validate(content, candidates, node_names):
    """
    从 LLM 输出中提取节点名，并严格校验。
    三层防护：JSON解析 → 候选列表校验 → 全图校验 → fallback
    """
    # 第一层：用正则提取 JSON
    json_match = re.search(r'\{.*?\}', content, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            candidate = data.get("start_node", "").strip()

            # 第二层：必须在候选列表中
            if candidate in candidates:
                print(f"✅ 选中节点：{candidate}")
                return candidate

            # 第三层：候选列表没有，但在全图中
            if candidate in node_names:
                print(f"⚠️ 节点在全图但不在候选中，仍然接受：{candidate}")
                return candidate

            print(f"⚠️ 非法节点：{repr(candidate)}")
        except json.JSONDecodeError:
            print("⚠️ JSON解析失败")

    # Fallback：直接用语义筛选的第一名
    print(f"✅ Fallback 到语义最近节点：{candidates[0]}")
    return candidates[0]