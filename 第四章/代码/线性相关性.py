# %%
# ==========================================================
# Cell 1 : 读取真实河网 + 理论河网参数初始化
# ==========================================================

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import os

from shapely.geometry import LineString, Point
from collections import defaultdict

# -----------------------------
# 设置：中文显示与图片清晰度
# -----------------------------
plt.rcParams['font.sans-serif'] = ['STSong']   # 或 ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置全局图片输出清晰度为 800 DPI
plt.rcParams['figure.dpi'] = 800
plt.rcParams['savefig.dpi'] = 800

# -----------------------------
# 数据路径
# -----------------------------
DATA_DIR = "../../data/"
river_fp = os.path.join(DATA_DIR, "赣江某五级单元河流.shp")

# -----------------------------
# 读取真实河网
# -----------------------------
reaches_real_gdf = gpd.read_file(river_fp)

print("===== 真实河网读取完成 =====")
print("要素数：", len(reaches_real_gdf))
print("CRS：", reaches_real_gdf.crs)
print("字段：", list(reaches_real_gdf.columns))

# 若没有 reach_id，则自动补
if "reach_id" not in reaches_real_gdf.columns:
    reaches_real_gdf["reach_id"] = np.arange(len(reaches_real_gdf))

# -----------------------------
# 简单可视化：真实河网
# -----------------------------
fig, ax = plt.subplots(figsize=(6, 6))
reaches_real_gdf.plot(ax=ax, linewidth=0.6, color="steelblue")
ax.set_title("真实河网：赣江某五级单元")
plt.show()

# -----------------------------
# 理论河网参数
# -----------------------------
# 理论网络 A：63 reaches, RB=2, RL=2
theory_A_params = {
    "name": "Theory_A",
    "target_reaches": 63,
    "RB": 2,
    "RL": 2
}

# 理论网络 B：53 reaches, RB=3, RL=2
theory_B_params = {
    "name": "Theory_B",
    "target_reaches": 53,
    "RB": 3,
    "RL": 2
}

print("\n===== 理论河网参数 =====")
print("理论网络 A：", theory_A_params)
print("理论网络 B：", theory_B_params)

# -----------------------------
# 统一绘图风格：参考示意图
# -----------------------------
def plot_network_like_reference(gdf, panel_label=None, figsize=(4.2, 5.8), line_width=1.5):
    fig, ax = plt.subplots(figsize=figsize, facecolor="#f2f2f2")
    ax.set_facecolor("#f2f2f2")

    gdf.plot(ax=ax, linewidth=line_width, color="#222222")

    minx, miny, maxx, maxy = gdf.total_bounds
    dx = maxx - minx
    dy = maxy - miny
    pad_x = max(dx * 0.06, 1.0)
    pad_y = max(dy * 0.04, 1.0)

    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")

    if panel_label is not None:
        ax.text(
            0.02, 0.98, panel_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=13,
            color="#111111"
        )

    plt.tight_layout(pad=0.2)
    plt.show()


# %%
# ==========================================================
# Cell 2 : 重写——严格“同级汇合升级”的汇流型理论网络 A
#          63 reaches, RB=2, RL=2 (平级直线、绝对角度二叉树)
# ==========================================================

import math
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString
import matplotlib.pyplot as plt

def build_horton_confluent_network_A_v2(max_order=6, RL=2, base_length=1.0):
    """
    真正可用于 upstream 追踪的汇流型理论网络 A
    通过固定绝对开角递归二叉树构造，保证：
    - 总边数 63
    - from_node 为上游，to_node 为下游
    - 所有的左支流绝对平行，所有的右支流绝对平行
    - 同一阶数河流的交汇点完美落在同一条水平直线上
    """
    import numpy as np
    from shapely.geometry import LineString
    import geopandas as gpd

    node_xy = {}
    reaches = []
    next_node_id = 0
    next_reach_id = 0

    def add_node(x, y):
        nonlocal next_node_id
        nid = next_node_id
        node_xy[nid] = (float(x), float(y))
        next_node_id += 1
        return nid

    def add_reach(from_node, to_node, stream_order):
        nonlocal next_reach_id
        x1, y1 = node_xy[from_node]
        x2, y2 = node_xy[to_node]
        geom = LineString([(x1, y1), (x2, y2)])
        reaches.append({
            "reach_id": next_reach_id,
            "from_node": from_node,   # 上游端
            "to_node": to_node,       # 下游端
            "stream_order": stream_order,
            "reach_len": geom.length,
            "geometry": geom
        })
        next_reach_id += 1

    theta_branch = np.pi / 6  # 30度的绝对侧倾偏角

    def build_subtree(down_node, x, y, order, direction):
        # 当前阶的河流长度
        length = base_length * (RL ** (order - 1))
        
        # === 满足用户要求：如果为主干最底部，适当缩放长度，以免“图b”长竖线太长 ===
        if direction == 0 and order == max_order:
            length = length * 0.35
            
        # direction: 0为主干(垂直分布)，-1为绝对向左侧倾，1为绝对向右侧倾
        if direction == 0:
            up_x = x
            up_y = y + length
        else:
            up_x = x + direction * length * np.sin(theta_branch)
            up_y = y + length * np.cos(theta_branch)
            
        up_node = add_node(up_x, up_y)
        
        # 连线：从上游往下游流动
        add_reach(up_node, down_node, stream_order=order)
        
        # 若还能继续向子级衍生，则按照 -1 和 1 的绝对偏角生成左右子支流
        if order > 1:
            build_subtree(up_node, up_x, up_y, order - 1, direction=-1)
            build_subtree(up_node, up_x, up_y, order - 1, direction=1)

    # 1. 设置出水口位置（全图最低点）为 (0, 0)
    outlet_node = add_node(0.0, 0.0)
    
    # 2. 调用递归，首先生成垂直向上(direction=0)的主干
    build_subtree(outlet_node, 0.0, 0.0, max_order, direction=0)

    theoryA_gdf = gpd.GeoDataFrame(reaches, geometry="geometry", crs=None)
    return theoryA_gdf


# -----------------------------
# 生成严格汇流型理论网络 A
# -----------------------------
theoryA_gdf = build_horton_confluent_network_A_v2(
    max_order=6,
    RL=2,
    base_length=1.0
)

print("===== 严格汇流型理论网络 A 生成完成 =====")
print("reach 数：", len(theoryA_gdf))
print("字段：", list(theoryA_gdf.columns))

# 各阶河段数量统计
order_count = theoryA_gdf["stream_order"].value_counts().sort_index()
print("\n===== 各阶河段数量 =====")
print(order_count)

# 各阶长度统计
order_len = theoryA_gdf.groupby("stream_order")["reach_len"].mean()
print("\n===== 各阶平均长度 =====")
print(order_len)

# 可视化
fig, ax = plt.subplots(figsize=(6, 6))
# 使用纯黑线条进行展示绘制
theoryA_gdf.plot(ax=ax, linewidth=1.5, color="black")
ax.set_title("严格汇流型理论网络 A（缩短底层主段）")
ax.set_aspect("equal")
ax.axis("off")
plt.show()

# %%
# ==========================================================
# Cell 3 : 构造理论网络 B (RB=3, RL=2) ——等距侧枝分叉二叉/三叉树
# ==========================================================

import numpy as np
import geopandas as gpd
from shapely.geometry import LineString
import matplotlib.pyplot as plt

def build_horton_network_B(max_order=4, RL=2, base_length=1.0):
    """
    构造 RB=3 的理论网络 B
    特征：
    - 上一级河道会在 3 个固定位置各分出 1 条支流（分叉比 1:3）
    - 某级主河道长 L，每 L/3 距离出现一个分叉节点
    - 所有主河道上的分叉位置分布一致，并向外发散舒展
    """
    node_xy = {}
    reaches = []
    next_node_id = 0
    next_reach_id = 0

    def add_node(x, y):
        nonlocal next_node_id
        nid = next_node_id
        node_xy[nid] = (float(x), float(y))
        next_node_id += 1
        return nid

    def add_reach(from_node, to_node, stream_order):
        nonlocal next_reach_id
        x1, y1 = node_xy[from_node]
        x2, y2 = node_xy[to_node]
        geom = LineString([(x1, y1), (x2, y2)])
        reaches.append({
            "reach_id": next_reach_id,
            "from_node": from_node,
            "to_node": to_node,
            "stream_order": stream_order,
            "reach_len": geom.length,
            "geometry": geom
        })
        next_reach_id += 1

    # 张角设计为 60度 (pi/3)，以展现形体上更“舒展”、辐射范围更大
    theta_branch = np.pi / 3  

    def build_branch_B(down_node, x, y, angle, order):
        # 1 级河流是最末梢枝条，无后续侧枝，直接画整条线
        if order == 1:
            L = base_length
            up_x = x + L * np.cos(angle)
            up_y = y + L * np.sin(angle)
            up_node = add_node(up_x, up_y)
            add_reach(up_node, down_node, stream_order=1)
            return

        # 当前阶河流总长
        L = base_length * (RL ** (order - 1))
        # 三等分距 (每段长度一致)
        seg_L = L / 3.0
        
        cur_down = down_node
        cur_x = x
        cur_y = y
        
        # 将当前阶的主河道分成 3 段，端点处分别岔出 1 条低阶支流
        for i in range(1, 4):
            up_x = cur_x + seg_L * np.cos(angle)
            up_y = cur_y + seg_L * np.sin(angle)
            up_node = add_node(up_x, up_y)
            
            # 添加主河道的一段
            add_reach(up_node, cur_down, stream_order=order)
            
            # 为了“对称分布”，我们让枝条交替伸展，且顶端直行：
            # 在 1/3 处向左，在 2/3 处向右，在 3/3(顶端) 直行延伸
            if i == 1:
                b_angle = angle + theta_branch
            elif i == 2:
                b_angle = angle - theta_branch
            else: # i == 3
                b_angle = angle
                
            # 递归生成低一阶的支流
            build_branch_B(up_node, up_x, up_y, b_angle, order - 1)
            
            cur_down = up_node
            cur_x = up_x
            cur_y = up_y

    outlet_node = add_node(0.0, 0.0)
    # 起始主干竖直向上生成
    build_branch_B(outlet_node, 0.0, 0.0, np.pi / 2, max_order)

    return gpd.GeoDataFrame(reaches, geometry="geometry", crs=None)


# -----------------------------
# 生成严格汇流型理论网络 B
# -----------------------------
# 为尽量贴近目标范围，采用最高 4 阶来逼近 (完整逻辑的节段数将是 66)
theoryB_gdf = build_horton_network_B(max_order=4, RL=2, base_length=1.0)

print("===== 理论网络 B 生成完成 =====")
print("网络总 Segment(节段) 数：", len(theoryB_gdf))

order_count = theoryB_gdf["stream_order"].value_counts().sort_index()
print("\n===== 各阶河道片段 (Segment) 独立数量 =====")
print(order_count)

# 可视化
fig, ax = plt.subplots(figsize=(10, 10))
theoryB_gdf.plot(ax=ax, linewidth=1.5, color="black")
ax.set_title("理论汇流型网络 B (侧枝等距分布，形态舒展，RB=3)")
ax.set_aspect("equal")
ax.axis("off")
plt.show()

# %%
# ==========================================================
# Cell 3.1 : 将三个河网并排展示，仿造论文图例风格 (a), (b), (c)
# ==========================================================

import matplotlib.pyplot as plt

# 创建 1x3 的子图画布
fig, axes = plt.subplots(1, 3, figsize=(15, 6), facecolor="white")

# 准备循环数据：网络GDF与对应的标签
networks = [
    (reaches_real_gdf, "(a)"),
    (theoryA_gdf, "(b)"),
    (theoryB_gdf, "(c)")
]

for ax, (gdf, label) in zip(axes, networks):
    # 统一使用纯黑色绘制线条，模拟图片的简明风格
    gdf.plot(ax=ax, linewidth=1.2, color="black")
    
    # 【核心对齐技巧】：锁定范围为完美正方形，配合 aspect='equal' 保证三张图在同一视平线上
    minx, miny, maxx, maxy = gdf.total_bounds
    dx = maxx - minx
    dy = maxy - miny
    max_range = max(dx, dy)
    
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    
    # 手动设置X、Y极限强制边框变成方形，容纳所有线段并留有5%边距
    ax.set_xlim(cx - max_range / 2 * 1.05, cx + max_range / 2 * 1.05)
    ax.set_ylim(cy - max_range / 2 * 1.05, cy + max_range / 2 * 1.05)
    
    # 保持坐标比例一致，不拉伸变形
    ax.set_aspect("equal")
    
    # 隐藏坐标轴边框及刻度
    ax.axis("off")
    
    # 用 set_title 在正上方中间位置显示 (a), (b), (c)
    ax.set_title(label, loc='center', fontsize=18, fontweight='bold', pad=10)

# 自动调整子图间距并展示
plt.tight_layout()
plt.show()

# %%
# ==========================================================
# Cell 4 : 计算每个候选监测站位置的 η_k 和 Γ_k
#          （真实河网 + 理论网络 A + 理论网络 B）
# ==========================================================

import numpy as np
from collections import defaultdict

# ----------------------------------------------------------
# 工具函数 1：若缺少拓扑字段，则自动构建 from_node / to_node
# ----------------------------------------------------------

def round_coord_xy(x, y, nd=6):
    return (round(float(x), nd), round(float(y), nd))

def ensure_topology_fields(gdf, reach_id_col="reach_id", nd=6):
    """
    确保河网具备以下字段：
    - reach_id
    - from_node
    - to_node
    - reach_len

    如果缺少 from_node / to_node，则根据几何端点自动构建。
    """
    gdf = gdf.copy()

    if reach_id_col not in gdf.columns:
        gdf[reach_id_col] = np.arange(len(gdf))

    gdf[reach_id_col] = gdf[reach_id_col].astype(int)

    if "reach_len" not in gdf.columns:
        gdf["reach_len"] = gdf.geometry.length

    if ("from_node" in gdf.columns) and ("to_node" in gdf.columns):
        gdf["from_node"] = gdf["from_node"].astype(int)
        gdf["to_node"] = gdf["to_node"].astype(int)
        return gdf

    node_dict = {}
    next_node_id = 0

    from_nodes = []
    to_nodes = []

    for geom in gdf.geometry:
        coords = list(geom.coords)

        s = round_coord_xy(coords[0][0], coords[0][1], nd=nd)
        e = round_coord_xy(coords[-1][0], coords[-1][1], nd=nd)

        if s not in node_dict:
            node_dict[s] = next_node_id
            next_node_id += 1

        if e not in node_dict:
            node_dict[e] = next_node_id
            next_node_id += 1

        from_nodes.append(node_dict[s])
        to_nodes.append(node_dict[e])

    gdf["from_node"] = from_nodes
    gdf["to_node"] = to_nodes

    return gdf


# ----------------------------------------------------------
# 工具函数 2：计算单个河网中每条候选 reach 的 η_k 和 Γ_k
# ----------------------------------------------------------

def compute_eta_gamma_for_network(gdf, network_name="network"):
    """
    对河网中每一条 reach 作为候选监测站时，计算：
    - η_k = coverage area 内河段数
    - Γ_k = coverage area 内总长度

    返回
    ----
    gdf_out : GeoDataFrame
        原始 gdf 加上 eta_k / Gamma_k 字段
    summary : dict
        统计摘要
    """
    gdf = ensure_topology_fields(gdf)

    # ---------- reach -> node / length ----------
    reach_from_node = {}
    reach_to_node = {}
    reach_length = {}

    for _, row in gdf.iterrows():
        rid = int(row["reach_id"])
        reach_from_node[rid] = int(row["from_node"])
        reach_to_node[rid] = int(row["to_node"])
        reach_length[rid] = float(row["reach_len"])

    # ---------- node -> incoming reaches ----------
    node_to_in_reaches = defaultdict(list)
    for rid, node_down in reach_to_node.items():
        node_to_in_reaches[node_down].append(rid)

    # ---------- upstream tracing ----------
    def get_upstream_reaches(reach_id, include_self=True):
        reach_id = int(reach_id)

        visited = set()
        stack = [reach_id]

        while stack:
            cur_rid = stack.pop()

            if cur_rid in visited:
                continue

            visited.add(cur_rid)

            up_node = reach_from_node[cur_rid]

            for up_rid in node_to_in_reaches.get(up_node, []):
                if up_rid not in visited:
                    stack.append(up_rid)

        if not include_self:
            visited.discard(reach_id)

        return visited

    # ---------- 预计算 coverage ----------
    upstream_cache = {}
    for rid in gdf["reach_id"].tolist():
        upstream_cache[int(rid)] = get_upstream_reaches(rid, include_self=True)

    # ---------- 计算 η_k / Γ_k ----------
    eta_arr = np.zeros(len(gdf), dtype=int)
    Gamma_arr = np.zeros(len(gdf), dtype=float)

    rid_to_rowidx = {
        int(rid): idx
        for idx, rid in enumerate(gdf["reach_id"].tolist())
    }

    for rid, ups in upstream_cache.items():
        eta_k = len(ups)
        Gamma_k = sum(reach_length[r] for r in ups)

        row_idx = rid_to_rowidx[int(rid)]
        eta_arr[row_idx] = eta_k
        Gamma_arr[row_idx] = Gamma_k

    gdf["eta_k"] = eta_arr
    gdf["Gamma_k"] = Gamma_arr

    summary = {
        "network_name": network_name,
        "n_reaches": int(len(gdf)),
        "eta_min": int(gdf["eta_k"].min()),
        "eta_max": int(gdf["eta_k"].max()),
        "eta_mean": float(gdf["eta_k"].mean()),
        "Gamma_min": float(gdf["Gamma_k"].min()),
        "Gamma_max": float(gdf["Gamma_k"].max()),
        "Gamma_mean": float(gdf["Gamma_k"].mean()),
    }

    return gdf, summary


# ----------------------------------------------------------
# 1. 真实河网：计算 η_k 和 Γ_k
# ----------------------------------------------------------

real_eval_gdf, real_summary = compute_eta_gamma_for_network(
    reaches_real_gdf,
    network_name="Real_River_Network"
)

# ----------------------------------------------------------
# 2. 理论网络 A：计算 η_k 和 Γ_k
# ----------------------------------------------------------

theoryA_eval_gdf, theoryA_summary = compute_eta_gamma_for_network(
    theoryA_gdf,
    network_name="Theoretical_Network_A"
)

# ----------------------------------------------------------
# 3. 理论网络 B：计算 η_k 和 Γ_k
# ----------------------------------------------------------

theoryB_eval_gdf, theoryB_summary = compute_eta_gamma_for_network(
    theoryB_gdf,
    network_name="Theoretical_Network_B"
)


# ----------------------------------------------------------
# 4. 输出结果
# ----------------------------------------------------------

print("===== 真实河网：η_k / Γ_k 计算完成 =====")
print(real_summary)

print("\n===== 理论网络 A：η_k / Γ_k 计算完成 =====")
print(theoryA_summary)

print("\n===== 理论网络 B：η_k / Γ_k 计算完成 =====")
print(theoryB_summary)

print("\n真实河网前 5 条：")
display(
    real_eval_gdf[
        ["reach_id", "from_node", "to_node", "reach_len", "eta_k", "Gamma_k"]
    ].head()
)

show_cols_A = ["reach_id", "from_node", "to_node", "reach_len", "eta_k", "Gamma_k"]
if "stream_order" in theoryA_eval_gdf.columns:
    show_cols_A.insert(3, "stream_order")

print("\n理论网络 A 前 5 条：")
display(theoryA_eval_gdf[show_cols_A].head())

show_cols_B = ["reach_id", "from_node", "to_node", "reach_len", "eta_k", "Gamma_k"]
if "stream_order" in theoryB_eval_gdf.columns:
    show_cols_B.insert(3, "stream_order")

print("\n理论网络 B 前 5 条：")
display(theoryB_eval_gdf[show_cols_B].head())

# %%
# ==========================================================
# Cell 5 : 绘制 Γ_k - η_k 散点图，并做线性拟合与 R² 计算
#          （真实河网 + 理论网络 A + 理论网络 B）
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# 工具函数：线性拟合 + R² + 绘图
# ----------------------------------------------------------

def fit_and_plot_eta_gamma(gdf, network_name, ax=None, point_size=35, color="steelblue", title_label=""):
    """
    对给定河网的 (Gamma_k, eta_k) 做线性拟合并绘图

    拟合形式：
        eta_k = a * Gamma_k + b

    返回
    ----
    result : dict
        包含 slope, intercept, R2
    """
    x = gdf["Gamma_k"].to_numpy(dtype=float)
    y = gdf["eta_k"].to_numpy(dtype=float)

    # 线性拟合：y = a x + b
    a, b = np.polyfit(x, y, 1)
    y_pred = a * x + b

    # R²
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    # 散点
    ax.scatter(x, y, s=point_size, alpha=0.75, color=color, edgecolors="none")

    # 拟合线
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = a * x_line + b
    ax.plot(x_line, y_line, color="red", linewidth=2)

    ax.set_title(title_label)
    ax.set_xlabel("Γₖ")
    ax.set_ylabel("ηₖ")

    eq_text = f"ηₖ = {a:.6f}·Γₖ + {b:.3f}\n$R^2$ = {R2:.4f}"
    ax.text(
        0.05, 0.95, eq_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85)
    )

    result = {
        "network_name": network_name,
        "slope": a,
        "intercept": b,
        "R2": R2
    }

    return result


# ----------------------------------------------------------
# 1. 并排绘图：真实河网 + 理论网络 A + 理论网络 B
#    (c) 在 (a)(b) 的中间下方
# ----------------------------------------------------------

fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3)

ax_a = fig.add_subplot(gs[0, 0:2])
ax_b = fig.add_subplot(gs[0, 2:4])
ax_c = fig.add_subplot(gs[1, 1:3])

real_fit_result = fit_and_plot_eta_gamma(
    real_eval_gdf,
    network_name="Real River Network",
    ax=ax_a,
    point_size=50,
    color="steelblue",
    title_label="(a)"
)

theoryA_fit_result = fit_and_plot_eta_gamma(
    theoryA_eval_gdf,
    network_name="Theoretical Network A",
    ax=ax_b,
    point_size=35,
    color="darkorange",
    title_label="(b)"
)

theoryB_fit_result = fit_and_plot_eta_gamma(
    theoryB_eval_gdf,
    network_name="Theoretical Network B",
    ax=ax_c,
    point_size=35,
    color="forestgreen",
    title_label="(c)"
)


plt.tight_layout()
plt.show()

# %%
# ==========================================================
# Cell 7 : 美化版 Γ_k - η_k 线性拟合图
#          放大并加粗横纵坐标数值与符号字体，去除图例
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt


def fit_and_plot_eta_gamma_styled(
    gdf,
    network_name,
    ax,
    point_size=35,
    color="steelblue",
    title_label="",
):
    """对给定河网的 (Gamma_k, eta_k) 做线性拟合并绘图（样式增强版）。"""
    x = gdf["Gamma_k"].to_numpy(dtype=float)
    y = gdf["eta_k"].to_numpy(dtype=float)

    # 线性拟合：eta_k = a * Gamma_k + b
    a, b = np.polyfit(x, y, 1)
    y_pred = a * x + b

    # R²
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # 散点与拟合线
    ax.scatter(
        x,
        y,
        s=point_size,
        alpha=0.8,
        color=color,
        edgecolors="none",
    )

    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = a * x_line + b
    ax.plot(
        x_line,
        y_line,
        color="crimson",
        linewidth=2.5,
    )

    # 标题与坐标轴（放大 + 加粗）
    ax.set_title(title_label, fontsize=14, fontweight="bold")
    ax.set_xlabel("Γₖ", fontsize=14, fontweight="bold")
    ax.set_ylabel("ηₖ", fontsize=14, fontweight="bold")

    # 坐标轴刻度字体（放大 + 加粗）
    ax.tick_params(axis="both", labelsize=12, width=1.2)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    # 拟合方程文字
    eq_text = f"ηₖ = {a:.6f}·Γₖ + {b:.3f}\n$R^2$ = {r2:.4f}"
    ax.text(
        0.04,
        0.96,
        eq_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
    )

    return {"network_name": network_name, "slope": a, "intercept": b, "R2": r2}


# 并排绘图：(a)(b) 上排，(c) 居中下排
fig = plt.figure(figsize=(13, 10))
gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3)

ax_a = fig.add_subplot(gs[0, 0:2])
ax_b = fig.add_subplot(gs[0, 2:4])
ax_c = fig.add_subplot(gs[1, 1:3])

real_fit_result = fit_and_plot_eta_gamma_styled(
    real_eval_gdf,
    network_name="Real River Network",
    ax=ax_a,
    point_size=50,
    color="steelblue",
    title_label="(a) 真实河网中 η 与 Γ 的线性拟合结果",
)

theoryA_fit_result = fit_and_plot_eta_gamma_styled(
    theoryA_eval_gdf,
    network_name="Theoretical Network A",
    ax=ax_b,
    point_size=35,
    color="darkorange",
    title_label="(b) 理论网络 a 中 η 与 Γ 的线性拟合结果",
)

theoryB_fit_result = fit_and_plot_eta_gamma_styled(
    theoryB_eval_gdf,
    network_name="Theoretical Network B",
    ax=ax_c,
    point_size=35,
    color="forestgreen",
    title_label="(c) 理论网络 b 中 η 与 Γ 的线性拟合结果",
)

plt.tight_layout()
plt.show()

# %%
# ==========================================================
# Cell 6 : 图4验证
#          验证 E 与 Var(η_k)、F 与 Var(Γ_k) 的正相关
#          （真实河网 + 理论网络 A + 理论网络 B，ε = 3）
# ==========================================================

import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS_FIG4 = 3   # 与论文图4一致，采用 ε = 3

# ----------------------------------------------------------
# 工具函数 1：为一个河网准备组合评价所需缓存
# ----------------------------------------------------------

def prepare_network_bundle(gdf, network_name="network"):
    """
    为站点组合评价准备缓存：
    - reach_ids
    - h0, G0
    - upstream_cache
    - outlet_reach（这里沿用 Γ_k 最大的候选点）
    """
    gdf = ensure_topology_fields(gdf).copy()
    gdf["reach_id"] = gdf["reach_id"].astype(int)

    # reach -> node / length
    reach_from_node = {}
    reach_to_node = {}
    reach_length = {}

    for _, row in gdf.iterrows():
        rid = int(row["reach_id"])
        reach_from_node[rid] = int(row["from_node"])
        reach_to_node[rid] = int(row["to_node"])
        reach_length[rid] = float(row["reach_len"])

    # node -> incoming reaches
    node_to_in_reaches = defaultdict(list)
    for rid, node_down in reach_to_node.items():
        node_to_in_reaches[node_down].append(rid)

    # upstream tracing
    def get_upstream_reaches(reach_id, include_self=True):
        reach_id = int(reach_id)
        visited = set()
        stack = [reach_id]

        while stack:
            cur_rid = stack.pop()
            if cur_rid in visited:
                continue
            visited.add(cur_rid)

            up_node = reach_from_node[cur_rid]
            for up_rid in node_to_in_reaches.get(up_node, []):
                if up_rid not in visited:
                    stack.append(up_rid)

        if not include_self:
            visited.discard(reach_id)
        return visited

    # upstream cache
    upstream_cache = {}
    for rid in gdf["reach_id"].tolist():
        upstream_cache[int(rid)] = get_upstream_reaches(rid, include_self=True)

    # 单点 η_k / Γ_k
    eta_single = {}
    Gamma_single = {}
    for rid, ups in upstream_cache.items():
        eta_single[rid] = len(ups)
        Gamma_single[rid] = sum(reach_length[r] for r in ups)

    h0 = len(gdf)
    G0 = float(sum(reach_length.values()))

    # outlet：单点 Γ_k 最大
    outlet_reach = max(Gamma_single, key=Gamma_single.get)

    return {
        "network_name": network_name,
        "gdf": gdf,
        "reach_ids": gdf["reach_id"].tolist(),
        "reach_length": reach_length,
        "upstream_cache": upstream_cache,
        "h0": h0,
        "G0": G0,
        "outlet_reach": outlet_reach
    }


# ----------------------------------------------------------
# 工具函数 2：对一个站点组合计算 E / F / 方差
# ----------------------------------------------------------

def evaluate_station_set_EF_variance(stations, bundle):
    """
    对一个完整站点组合（含 outlet）计算：
    - η_k 列表
    - Γ_k 列表
    - E
    - F
    - Var(η_k)
    - Var(Γ_k)
    """
    upstream_cache = bundle["upstream_cache"]
    reach_length = bundle["reach_length"]
    h0 = bundle["h0"]
    G0 = bundle["G0"]

    covered = set()
    eta_list = []
    Gamma_list = []

    for rid in stations:
        cov = upstream_cache[rid] - covered
        eta_k = len(cov)
        Gamma_k = sum(reach_length[r] for r in cov)

        eta_list.append(eta_k)
        Gamma_list.append(Gamma_k)

        covered |= cov

    # E
    E_value = 0.0
    for hk in eta_list:
        if hk > 0:
            E_value += hk * np.log2(hk)
    E_value /= h0

    # F
    F_value = 0.0
    for hk, Gk in zip(eta_list, Gamma_list):
        if hk > 0:
            F_value += Gk * np.log2(hk)
    F_value /= G0

    var_eta = float(np.var(eta_list))
    var_Gamma = float(np.var(Gamma_list))

    return {
        "stations": stations,
        "eta_list": eta_list,
        "Gamma_list": Gamma_list,
        "E": float(E_value),
        "F": float(F_value),
        "var_eta": var_eta,
        "var_Gamma": var_Gamma
    }


# ----------------------------------------------------------
# 工具函数 3：枚举 ε=3 的所有组合
# ----------------------------------------------------------

def enumerate_eps3_for_fig4(bundle):
    """
    固定一个 outlet，枚举 ε=3 的全部组合：
    [普通站1,普通站2, outlet]
    """
    outlet = bundle["outlet_reach"]
    candidate_reaches = [rid for rid in bundle["reach_ids"] if rid != outlet]

    results = []

    for combo in itertools.combinations(candidate_reaches, 2):
        stations = list(combo) + [outlet]
        res = evaluate_station_set_EF_variance(stations, bundle)
        results.append(res)

    df = pd.DataFrame(results)

    # 归一化方差（与论文图4风格一致）
    df["norm_var_eta"] = df["var_eta"] / df["var_eta"].max() if df["var_eta"].max() > 0 else np.nan
    df["norm_var_Gamma"] = df["var_Gamma"] / df["var_Gamma"].max() if df["var_Gamma"].max() > 0 else np.nan

    return df


# ----------------------------------------------------------
# 1. 准备三个河网
# ----------------------------------------------------------

real_bundle = prepare_network_bundle(real_eval_gdf, network_name="Real River Network")
theoryA_bundle = prepare_network_bundle(theoryA_eval_gdf, network_name="Theoretical Network A")
theoryB_bundle = prepare_network_bundle(theoryB_eval_gdf, network_name="Theoretical Network B")

print("真实河网 outlet:", real_bundle["outlet_reach"])
print("理论网络A outlet:", theoryA_bundle["outlet_reach"])
print("理论网络B outlet:", theoryB_bundle["outlet_reach"])

# ----------------------------------------------------------
# 2. 枚举 ε=3 的全部组合
# ----------------------------------------------------------

print("\n开始枚举真实河网 ε=3 ...")
real_fig4_df = enumerate_eps3_for_fig4(real_bundle)
print("真实河网组合数 =", len(real_fig4_df))

print("\n开始枚举理论网络 A ε=3 ...")
theoryA_fig4_df = enumerate_eps3_for_fig4(theoryA_bundle)
print("理论网络 A 组合数 =", len(theoryA_fig4_df))

print("\n开始枚举理论网络 B ε=3 ...")
theoryB_fig4_df = enumerate_eps3_for_fig4(theoryB_bundle)
print("理论网络 B 组合数 =", len(theoryB_fig4_df))

# ----------------------------------------------------------
# 3. 绘图：图4(a)(b)
# ----------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# (a) E vs Var(η_k)
axes[0].scatter(
    real_fig4_df["norm_var_eta"], real_fig4_df["E"],
    s=18, marker="o", color="black", alpha=0.65, label="真实河网"
)
axes[0].scatter(
    theoryA_fig4_df["norm_var_eta"], theoryA_fig4_df["E"],
    s=24, marker="o", facecolors="none", edgecolors="darkorange", alpha=0.85,
    label="理论网络 A"
)
axes[0].scatter(
    theoryB_fig4_df["norm_var_eta"], theoryB_fig4_df["E"],
    s=24, marker="^", facecolors="none", edgecolors="forestgreen", alpha=0.85,
    label="理论网络 B"
)
axes[0].set_xlabel("$\\eta_k$ 的归一化方差", fontsize=14, fontweight="bold")
axes[0].set_ylabel("E", fontsize=14, fontweight="bold")
axes[0].set_title("(a) E与$\\eta_k$方差的关系", fontsize=14, fontweight="bold")
axes[0].legend()

# (b) F vs Var(Γ_k)
axes[1].scatter(
    real_fig4_df["norm_var_Gamma"], real_fig4_df["F"],
    s=18, marker="o", color="black", alpha=0.65, label="真实河网"
)
axes[1].scatter(
    theoryA_fig4_df["norm_var_Gamma"], theoryA_fig4_df["F"],
    s=24, marker="o", facecolors="none", edgecolors="darkorange", alpha=0.85,
    label="理论网络 a"
)
axes[1].scatter(
    theoryB_fig4_df["norm_var_Gamma"], theoryB_fig4_df["F"],
    s=24, marker="^", facecolors="none", edgecolors="forestgreen", alpha=0.85,
    label="理论网络 b"
)
axes[1].set_xlabel("$\\Gamma_k$ 的归一化方差", fontsize=14, fontweight="bold")
axes[1].set_ylabel("F", fontsize=14, fontweight="bold")
axes[1].set_title("(b) F与$\\Gamma_k$方差的关系", fontsize=14, fontweight="bold")
axes[1].legend()

for ax in axes:
    ax.tick_params(axis="both", labelsize=12, width=1.2)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# 4. 计算相关系数（辅助说明“正相关”）
# ----------------------------------------------------------

fig4_summary = pd.DataFrame([
    {
        "network_name": "Real River Network",
        "corr(E, var_eta)": real_fig4_df["E"].corr(real_fig4_df["var_eta"]),
        "corr(F, var_Gamma)": real_fig4_df["F"].corr(real_fig4_df["var_Gamma"]),
        "n_combinations": len(real_fig4_df)
    },
    {
        "network_name": "Theoretical Network A",
        "corr(E, var_eta)": theoryA_fig4_df["E"].corr(theoryA_fig4_df["var_eta"]),
        "corr(F, var_Gamma)": theoryA_fig4_df["F"].corr(theoryA_fig4_df["var_Gamma"]),
        "n_combinations": len(theoryA_fig4_df)
    },
    {
        "network_name": "Theoretical Network B",
        "corr(E, var_eta)": theoryB_fig4_df["E"].corr(theoryB_fig4_df["var_eta"]),
        "corr(F, var_Gamma)": theoryB_fig4_df["F"].corr(theoryB_fig4_df["var_Gamma"]),
        "n_combinations": len(theoryB_fig4_df)
    }
])

print("===== 图4相关性摘要 =====")
display(fig4_summary)


# %%



