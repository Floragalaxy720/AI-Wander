from openai import OpenAI
import os


def explain_step(current_node, next_node, path_history):
    """
    逐步解释模式：解释当前节点 → 下一节点的跳转逻辑。
    在 Wander Mode 2.0 的每一步调用。
    """
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )

    history_str = " → ".join(path_history) if path_history else "（起点）"

    prompt = f"""你是 AI Wander 的知识漫游向导。

用户的漂流轨迹：{history_str}
当前节点：{current_node}
即将跳转到：{next_node}

请用2-3句话解释：
1. 为什么从「{current_node}」跳转到「{next_node}」是有意义的？
2. 这次跳转打开了什么新视角？

要求：中文，有趣，不超过80字。不要标题，直接说。"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"（AI解释暂时不可用：{e}）"


def explain_path(path):
    """
    全路径解释模式：一次性解释整条路径。
    保留原有功能，供一次性生成路线时使用。
    """
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )

    route = "\n".join([f"{i+1}. {node}" for i, node in enumerate(path)])

    prompt = f"""你是 AI Wander 的知识漫游向导，风格像博学又有趣的旅行导游。

用户完成了这条知识探索路线：
{route}

请用 Markdown 格式完成三个部分：

## 🌀 隐藏主题
整条路线背后的核心思想，一两句点睛。

## 🔗 跳转解析
每次知识跳转为什么合理，每次跳转一行。

## 💡 探索任务
一个开放性思考题，激发继续探索。

要求：中文，有趣，跨学科，300字以内。"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"⚠️ AI 解说生成失败：{e}"
