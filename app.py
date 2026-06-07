import streamlit as st
from dotenv import load_dotenv
import random

load_dotenv()

from core.graph_builder import load_graph, load_nodes
from core.recommender import get_next_candidates, generate_path, load_cluster_map
from core.explainer import explain_step, explain_path
from core.interest_mapper import recommend_start_node

# ------------------
# 页面配置
# ------------------

st.set_page_config(
    page_title="AI Wander",
    page_icon="🧭",
    layout="wide"
)

# ------------------
# 数据加载（缓存，只加载一次）
# ------------------

@st.cache_resource
def get_graph():
    return load_graph()

@st.cache_resource
def get_nodes():
    return load_nodes()

@st.cache_resource
def get_cluster_map():
    return load_cluster_map()

G = get_graph()
nodes = get_nodes()
cluster_map = get_cluster_map()

node_names = [node["name"] for node in nodes]
node_lookup = {node["name"]: node for node in nodes}

# ------------------
# Session State 初始化
# 这是 Wander 2.0 的核心：用 session_state 保存漂流状态，
# 这样每次用户点击按钮，页面刷新后状态也不会丢失。
# ------------------

def init_session():
    if "mode" not in st.session_state:
        st.session_state.mode = "input"          # 当前界面模式：input / wandering
    if "current_node" not in st.session_state:
        st.session_state.current_node = None     # 当前所在节点
    if "path_history" not in st.session_state:
        st.session_state.path_history = []       # 已走过的路径
    if "visited" not in st.session_state:
        st.session_state.visited = set()         # 已访问节点集合
    if "last_explanation" not in st.session_state:
        st.session_state.last_explanation = None # 上一步的AI解释

init_session()

# ------------------
# 辅助函数
# ------------------

def start_wander(user_input):
    """点击「开始漂流」后的初始化逻辑"""
    with st.spinner("🔍 AI 正在理解你的兴趣，寻找起点..."):
        start_node = recommend_start_node(user_input, node_names)

    st.session_state.current_node = start_node
    st.session_state.path_history = [start_node]
    st.session_state.visited = {start_node}
    st.session_state.last_explanation = None
    st.session_state.mode = "wandering"


def move_to_node(next_node):
    """漂流到下一个节点"""
    current = st.session_state.current_node
    history = st.session_state.path_history

    # 调用 AI 解释这次跳转
    with st.spinner("🧠 AI 正在解释这次跳转..."):
        explanation = explain_step(current, next_node, history)

    st.session_state.last_explanation = explanation
    st.session_state.path_history.append(next_node)
    st.session_state.visited.add(next_node)
    st.session_state.current_node = next_node


def reset():
    """重置所有状态，回到输入界面"""
    for key in ["mode", "current_node", "path_history", "visited", "last_explanation"]:
        if key in st.session_state:
            del st.session_state[key]
    init_session()

# ------------------
# 界面渲染
# ------------------

st.title("🧭 AI Wander 2.0")
st.caption("沿着知识的边缘漂流，每一步都由你决定")

# ══════════════════════════════
# 模式一：输入界面
# ══════════════════════════════

if st.session_state.mode == "input":

    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("✨ 你在思考什么？")
        user_input = st.text_area(
            label="input",
            label_visibility="hidden",
            placeholder="例如：人类如何感知时间 / 我对量子力学很好奇 / 语言是如何影响思维的",
            height=120
        )

        if st.button("🌊 开始漂流", use_container_width=True, type="primary"):
            if user_input.strip() == "":
                st.warning("请先输入你在思考的问题")
            else:
                start_wander(user_input)
                st.rerun()  # 刷新页面，切换到漂流界面

    with col2:
        st.subheader("📖 怎么玩？")
        st.markdown("""
1. **输入你的兴趣或问题** — 任何你最近在想的事
2. **AI 定位起点** — 语义匹配最相关的知识节点
3. **每步选择下一站** — 看到候选节点，选你最感兴趣的
4. **AI 解释每次跳转** — 告诉你这次连接背后的逻辑
5. **积累你的漂流轨迹** — 结束时生成完整解读
        """)

# ══════════════════════════════
# 模式二：漂流界面
# ══════════════════════════════

elif st.session_state.mode == "wandering":

    current = st.session_state.current_node
    history = st.session_state.path_history
    visited = st.session_state.visited

    # 顶部控制栏
    col_title, col_reset = st.columns([4, 1])
    with col_title:
        st.subheader(f"🌊 漂流中 · 已走 {len(history)} 步")
    with col_reset:
        if st.button("↩ 重新开始"):
            reset()
            st.rerun()

    st.markdown("---")

    # 主区域：左栏当前节点 + 右栏轨迹
    col_main, col_history = st.columns([3, 2])

    with col_main:

        # 当前节点信息
        node_info = node_lookup.get(current, {})
        st.markdown(f"## 📍 {current}")
        st.caption(
            f"领域：{node_info.get('field', '—')} ｜ 难度：{'⭐' * node_info.get('difficulty', 1)}"
        )
        st.write(node_info.get("description", ""))

        # 显示上一步的 AI 解释
        if st.session_state.last_explanation:
            st.info(f"💬 {st.session_state.last_explanation}")

        st.markdown("---")

        # 获取下一步候选节点
        candidates = get_next_candidates(G, current, visited, cluster_map, n=4)

        if candidates:
            st.markdown("### 🔀 选择下一站")

            # 判断每个候选节点是否跨 cluster（标记探索感）
            current_cluster = cluster_map.get(current)

            cols = st.columns(len(candidates))
            for i, candidate in enumerate(candidates):
                cand_info = node_lookup.get(candidate, {})
                is_cross = cluster_map.get(candidate) != current_cluster

                with cols[i]:
                    # 跨 cluster 的节点加"🌐 跨域"标签
                    label = "🌐 跨域" if is_cross else "🔗 相关"
                    st.markdown(f"**{label}**")
                    st.markdown(f"**{candidate}**")
                    st.caption(cand_info.get("field", ""))

                    if st.button("选择 →", key=f"choose_{candidate}"):
                        move_to_node(candidate)
                        st.rerun()

        else:
            # 没有未访问的邻居节点了
            st.warning("🏝️ 已到达这片知识海域的边缘，无法继续前进")

        # 随机漂流按钮
        if candidates:
            st.markdown("")
            if st.button("🎲 随机漂流一步", use_container_width=True):
                move_to_node(random.choice(candidates))
                st.rerun()

        # 生成完整路径解读
        st.markdown("---")
        if len(history) >= 3:
            if st.button("🧠 生成完整路线解读", use_container_width=True):
                with st.spinner("AI 正在分析你的漂流轨迹..."):
                    full_explanation = explain_path(history)
                st.markdown("---")
                st.markdown(full_explanation)

    with col_history:
        st.subheader("🗺️ 漂流轨迹")

        for i, node_name in enumerate(history):
            info = node_lookup.get(node_name, {})
            is_current = (node_name == current)

            if is_current:
                st.markdown(f"**📍 {i+1}. {node_name}**")
                st.caption(f"← 当前位置")
            else:
                st.markdown(f"{i+1}. {node_name}")
                st.caption(info.get("field", ""))

            if i < len(history) - 1:
                st.markdown("↓")
