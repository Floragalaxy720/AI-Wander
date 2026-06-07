import json


def load_cluster_map():

    with open(
        "data/clusters.json",
        "r",
        encoding="utf-8"
    ) as f:

        clusters = json.load(f)

    cluster_map = {}

    for cluster in clusters:

        cluster_id = cluster["id"]

        for node in cluster["nodes"]:

            cluster_map[node] = cluster_id

    return cluster_map
