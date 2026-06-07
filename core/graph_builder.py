import json
import networkx as nx


def load_graph():
    """
    从 JSON 文件加载知识图谱，返回 NetworkX Graph 对象。
    """

    with open("data/knowledge_base.json", "r", encoding="utf-8") as f:
        nodes = json.load(f)

    with open("data/knowledge_graph_edges.json", "r", encoding="utf-8") as f:
        edges = json.load(f)

    G = nx.Graph()

    for node in nodes:
        G.add_node(
            node["name"],
            field=node["field"],
            difficulty=node["difficulty"],
            description=node["description"]
        )

    for edge in edges:
        G.add_edge(
            edge["source"],
            edge["target"],
            relation=edge["relation"]
        )

    return G


def load_nodes():
    """
    加载节点列表（原始 JSON 格式，包含所有节点信息）。
    """
    with open("data/knowledge_base.json", "r", encoding="utf-8") as f:
        return json.load(f)