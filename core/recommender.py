import random
import json
import os


def load_cluster_map():
    cluster_path = "data/clusters.json"
    if not os.path.exists(cluster_path):
        return {}

    with open(cluster_path, "r", encoding="utf-8") as f:
        clusters = json.load(f)

    cluster_map = {}
    for cluster in clusters:
        cluster_id = cluster.get("id", cluster.get("cluster_id", 0))
        for node in cluster.get("nodes", []):
            cluster_map[node] = cluster_id

    return cluster_map


def get_next_candidates(G, current_node, visited, cluster_map, n=4):
    neighbors = list(G.neighbors(current_node))
    candidates = [node for node in neighbors if node not in visited]

    if not candidates:
        return []

    current_cluster = cluster_map.get(current_node)
    cross_cluster = [c for c in candidates if cluster_map.get(c) != current_cluster]
    same_cluster = [c for c in candidates if cluster_map.get(c) == current_cluster]

    ordered = cross_cluster + same_cluster
    return ordered[:n]


def generate_path(G, start_node, path_length=5):
    if start_node not in G.nodes:
        start_node = random.choice(list(G.nodes))

    cluster_map = load_cluster_map()
    path = [start_node]
    visited = set(path)
    current = start_node

    while len(path) < path_length:
        candidates = get_next_candidates(G, current, visited, cluster_map)
        if not candidates:
            break
        next_node = random.choice(candidates)
        path.append(next_node)
        visited.add(next_node)
        current = next_node

    return path