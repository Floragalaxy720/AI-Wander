import json
import re


def load_nodes_with_descriptions():
    with open("data/knowledge_base.json", "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text):
    """
    把中文文本拆成单字 + 双字词的集合，用于关键词重叠计算。
    不需要安装任何额外库。
    """
    text = re.sub(r'[^\w\u4e00-\u9fff]', '', text)
    tokens = set()
    for i in range(len(text)):
        tokens.add(text[i])           # 单字
        if i + 2 <= len(text):
            tokens.add(text[i:i+2])   # 双字词
    return tokens


def score_node(user_tokens, node):
    """
    计算用户输入和某个节点的语义相关分数。
    综合节点名称、领域、描述三个维度。
    """
    # 把节点的所有文本合并，名称权重更高（重复两次）
    node_text = node["name"] * 2 + node["field"] + node["description"]
    node_tokens = tokenize(node_text)

    # 计算 Jaccard 相似度：交集 / 并集
    intersection = len(user_tokens & node_tokens)
    union = len(user_tokens | node_tokens)

    if union == 0:
        return 0
    return intersection / union


def get_candidate_nodes(user_input, top_k=8):
    """
    从全部节点中，用语义相关性筛选出 Top-K 个候选节点。
    这是解决"语义漂移"问题的核心：让 LLM 只在相关节点中选择。

    返回：候选节点名称列表（按相关性排序）
    """
    nodes = load_nodes_with_descriptions()
    user_tokens = tokenize(user_input)

    scored = []
    for node in nodes:
        score = score_node(user_tokens, node)
        scored.append((node["name"], score))

    # 按分数降序排列
    scored.sort(key=lambda x: x[1], reverse=True)

    # 取 Top-K，但如果前几名分数都是 0（完全没重叠），也保留前 K 个作为 fallback
    candidates = [name for name, _ in scored[:top_k]]

    print(f"🔍 语义筛选结果（Top {top_k}）：")
    for name, score in scored[:top_k]:
        print(f"   {name}：{score:.4f}")

    return candidates
