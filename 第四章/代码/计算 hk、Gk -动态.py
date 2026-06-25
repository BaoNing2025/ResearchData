# %%
# ===================== 单元格 1：读取已分段河网并查看坐标系 =====================
import geopandas as gpd
import matplotlib.pyplot as plt

# 若需要中文显示可以加上这两行（可选）
plt.rcParams['font.sans-serif'] = ['STSong']   # 或者 ['SimHei'] 等
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = '../../data-result/'

# 读取你刚才生成的“已分段河网”shp
river_fp = DATA_DIR + '赣江河流_清洗后_内部交点手工切线后.shp'
reaches_gdf = gpd.read_file(river_fp)

print("读取到的要素数：", len(reaches_gdf))
print("当前 CRS:", reaches_gdf.crs)

# 简单画一下看是否正常
fig, ax = plt.subplots(figsize=(6, 6))
reaches_gdf.plot(ax=ax, linewidth=0.5)
ax.set_title("分段后的河网（reach 网络）")
plt.show()


# %%
# ===================== 单元格 2：构建拓扑（from_node / to_node） =====================
from shapely.geometry import Point

def round_coord(pt, nd=6):
    """用于消除浮点误差，把坐标标准化成 tuple"""
    return (round(pt.x, nd), round(pt.y, nd))

# 1. 提取每条 reach 的端点
start_points = []
end_points = []

for geom in reaches_gdf.geometry:
    coords = list(geom.coords)
    start_points.append(Point(coords[0]))
    end_points.append(Point(coords[-1]))

reaches_gdf["start_pt"] = start_points
reaches_gdf["end_pt"] = end_points

# 2. 将端点坐标量化后映射为 node_id
node_dict = {}      # (x,y) → node_id
node_list = []      # id → (x,y)
next_id = 0

from_nodes = []
to_nodes = []

for i, row in reaches_gdf.iterrows():
    s = round_coord(row["start_pt"])
    e = round_coord(row["end_pt"])
    
    # start node
    if s not in node_dict:
        node_dict[s] = next_id
        node_list.append(s)
        next_id += 1
    from_nodes.append(node_dict[s])
    
    # end node
    if e not in node_dict:
        node_dict[e] = next_id
        node_list.append(e)
        next_id += 1
    to_nodes.append(node_dict[e])

# 写入 GeoDataFrame
reaches_gdf["from_node"] = from_nodes
reaches_gdf["to_node"] = to_nodes

print("构建拓扑完成。")
print("总节点数 =", len(node_list))
print("示例前5条：")
print(reaches_gdf[["reach_id", "from_node", "to_node"]].head())

# 可选：检查是否有方向不一致的情况（应该是 DAG）
print("\n是否存在 from_node == to_node 的异常情况？", 
      any(reaches_gdf["from_node"] == reaches_gdf["to_node"]))


# %%
# ===================== 单元格 3：构建上游索引 + 上游追踪函数 =====================

from collections import defaultdict

# 保险：如果没有 reach_id，就按行号补一个
if "reach_id" not in reaches_gdf.columns:
    reaches_gdf["reach_id"] = reaches_gdf.index

# 1. 构建一些便捷字典：reach_id -> from_node / to_node / length
reach_from_node = {}
reach_to_node = {}
reach_length = {}

for i, row in reaches_gdf.iterrows():
    rid = int(row["reach_id"])
    reach_from_node[rid] = int(row["from_node"])
    reach_to_node[rid] = int(row["to_node"])
    reach_length[rid] = float(row.geometry.length)

# 2. 构建“上游索引”：node -> 所有以该 node 为下游端点的河段（这些河段流入该节点）
node_to_in_reaches = defaultdict(list)
for rid, node_down in reach_to_node.items():
    node_to_in_reaches[node_down].append(rid)

print("上游索引构建完毕。")
print("示例：前 5 个节点的入流水段：")
example_nodes = list(node_to_in_reaches.keys())[:5]
for n in example_nodes:
    print(f"  node {n} <- reaches {node_to_in_reaches[n]}")

# 3. 上游追踪函数：给定一条河段的 reach_id，找到它所有上游河段
def get_upstream_reaches(reach_id, include_self=True):
    """
    返回：从 reach_id 的下游端点往上游追溯，能到达的所有河段集合(set)
    include_self=True 表示把这条河段本身也算进去
    """
    start_node = reach_to_node[int(reach_id)]
    visited_reaches = set()
    stack_nodes = [start_node]

    while stack_nodes:
        node = stack_nodes.pop()
        # 所有以该 node 为“下游端点”的河段，都是流入这个节点的
        for rid in node_to_in_reaches.get(node, []):
            if rid in visited_reaches:
                continue
            visited_reaches.add(rid)
            # 继续往上游走：看这条河段的上游节点
            upstream_node = reach_from_node[rid]
            stack_nodes.append(upstream_node)

    if not include_self and reach_id in visited_reaches:
        visited_reaches.remove(reach_id)

    return visited_reaches

# 4. 简单测试：看几条河段的上游规模
print("\n=== 上游追踪测试 ===")
for test_rid in [0, 1, 2, 10, 20]:
    if test_rid not in reach_to_node:
        continue
    ups = get_upstream_reaches(test_rid, include_self=True)
    total_len = sum(reach_length[r] for r in ups)
    print(f"reach {test_rid}: 上游河段数 = {len(ups)}, 上游总长度 = {total_len:.2f} m")


# %%
# ===================== 单元格 4：计算每条候选点（reach）的 hk / Gk，并保存 =====================

import numpy as np
import os

print("开始计算每条候选点（每条 reach）对应的 hk / Gk ...")
reach_ids = list(reach_to_node.keys())

hk_arr = np.zeros(len(reaches_gdf), dtype=int)
Gk_arr = np.zeros(len(reaches_gdf), dtype=float)

# 为了防止 reach_id 不连续/不从0开始，先建 reach_id -> 行号 的映射
rid_to_rowidx = {int(rid): idx for idx, rid in enumerate(reaches_gdf["reach_id"].astype(int).tolist())}

# 主循环
for rid in reach_ids:
    ups = get_upstream_reaches(rid, include_self=True)
    hk = len(ups)
    Gk = sum(reach_length[r] for r in ups)

    row_idx = rid_to_rowidx[int(rid)]
    hk_arr[row_idx] = hk
    Gk_arr[row_idx] = Gk

# 写回表
reaches_gdf["hk"] = hk_arr
reaches_gdf["Gk"] = Gk_arr
reaches_gdf["reach_len"] = reaches_gdf.geometry.length  # 单条河段长度（后面也常用）

# 全网统计
h0 = len(reaches_gdf)
G0 = float(reaches_gdf["reach_len"].sum())

print("\n=== 全网统计 ===")
print(f"h0（河段总数） = {h0}")
print(f"G0（河网总长度） = {G0:.2f} m")

print("\n=== hk（上游河段数）统计 ===")
print(f"  min = {int(reaches_gdf['hk'].min())}")
print(f"  max = {int(reaches_gdf['hk'].max())}")
print(f"  mean= {float(reaches_gdf['hk'].mean()):.2f}")
print(f"  std = {float(reaches_gdf['hk'].std()):.2f}")

print("\n=== Gk（上游总长度）统计 ===")
print(f"  min = {float(reaches_gdf['Gk'].min()):.2f} m")
print(f"  max = {float(reaches_gdf['Gk'].max()):.2f} m")
print(f"  mean= {float(reaches_gdf['Gk'].mean()):.2f} m")
print(f"  std = {float(reaches_gdf['Gk'].std()):.2f} m")

# 找“最下游候选点”（通常是 Gk 最大 / hk 最大的那条）
idx_maxG = reaches_gdf["Gk"].idxmax()
idx_maxh = reaches_gdf["hk"].idxmax()

print("\n=== 可能的流域出口候选点（参考） ===")
print("  Gk 最大的 reach：", int(reaches_gdf.loc[idx_maxG, "reach_id"]),
      "Gk =", float(reaches_gdf.loc[idx_maxG, "Gk"]), "hk =", int(reaches_gdf.loc[idx_maxG, "hk"]))
print("  hk 最大的 reach：", int(reaches_gdf.loc[idx_maxh, "reach_id"]),
      "Gk =", float(reaches_gdf.loc[idx_maxh, "Gk"]), "hk =", int(reaches_gdf.loc[idx_maxh, "hk"]))

# 看前几条
print("\n示例前 10 条候选点（reach） hk/Gk：")
print(reaches_gdf[["reach_id", "from_node", "to_node", "reach_len", "hk", "Gk"]].head(10))

# 保存带 hk/Gk 的 shapefile
out_fp = os.path.join(DATA_DIR, "赣江河流_reach_含hkGk.shp")
reaches_gdf.drop(columns=["start_pt", "end_pt"], errors="ignore").to_file(out_fp, encoding="utf-8")
print("\n已保存：", out_fp)


# %%
# %%
# ===================== 单元格 5（动态平均版）：Uk 迭代选站（每轮更新 coverage/hk + 动态 h̄） =====================

import numpy as np

eps = 20   # 站点总数（最后一个是出口）
h0 = int(len(reaches_gdf))

print(f"=== Uk 选站开始（动态平均 + 每轮更新 coverage/hk）：ε = {eps} ===")
print(f"h0 = {h0}（河段总数）")

# ------- 1) 全部 reach_id -------
all_reaches = set(reaches_gdf["reach_id"].astype(int).tolist())

# ------- 2) 出口参考：用 Gk 最大的 reach 作为“出口站” -------
outlet_reach_id = int(reaches_gdf.loc[reaches_gdf["Gk"].idxmax(), "reach_id"])
outlet_node = int(reaches_gdf.loc[reaches_gdf["Gk"].idxmax(), "to_node"])
print(f"\n出口参考：reach_id = {outlet_reach_id}, outlet_node = {outlet_node}（最后一个站强制放这里）")

# 论文做法：出口（或出口等价点）不参与前 ε-1 轮竞争
max_hk_static = int(reaches_gdf["hk"].max())
outlet_equiv_reaches = set(
    reaches_gdf.loc[reaches_gdf["hk"] == max_hk_static, "reach_id"].astype(int).tolist()
)
print(f"检测到 hk 最大值（静态，仅用于识别出口等价点）= {max_hk_static}，出口等价 reach 数 = {len(outlet_equiv_reaches)}")

# ------- 3) 预计算缓存：每条 reach 的“全网上游集合” -------
print("\n开始预计算：每条 reach 的全网上游集合（用于每轮快速更新 coverage/hk）...")
upstream_cache = {rid: get_upstream_reaches(rid, include_self=True) for rid in all_reaches}
print("预计算完成。")

# ------- 4) 迭代选站 -------
selected_stations = []
covered_reaches = set()

# R：残余河段集合（尚未被任何站覆盖的河段）
R = set(all_reaches)

for step in range(1, eps):  # 选 eps-1 个，最后一个留给出口
    # 本轮剩余站点数（含出口站）：step=1 时还剩 eps 个；step=2 时还剩 eps-1 个...
    remaining_station_slots = eps - step + 1
    if remaining_station_slots <= 0:
        break

    # 动态平均：用“剩余河段 / 剩余站点数（含出口）”
    h_bar_t = len(R) / remaining_station_slots

    # 本轮可竞争候选：残余河段里，去掉出口等价点
    remaining_candidates = R - outlet_equiv_reaches
    if not remaining_candidates:
        print("\n[warning] 剩余可竞争候选点为空，提前结束。")
        break

    best_rid = None
    best_U = None
    best_hk = None
    best_cov = None

    # 对每个候选点：用 “残余 coverage = upstream ∩ R” 计算动态 hk，再算动态 Uk
    for rid in remaining_candidates:
        cov = upstream_cache[rid] & R
        hk_cur = len(cov)
        U = abs(hk_cur - h_bar_t)

        if (best_U is None) or (U < best_U) or (U == best_U and hk_cur < best_hk):
            best_U = U
            best_rid = rid
            best_hk = hk_cur
            best_cov = cov

    # 选中站点
    selected_stations.append(best_rid)

    # 更新：把该站点的 coverage（基于残余 R 的那部分）从 R 中移除
    before_R = len(R)
    R -= set(best_cov)
    after_R = len(R)

    newly_covered = set(best_cov) - covered_reaches
    covered_reaches |= set(best_cov)

    print(f"\n--- 第 {step} 个站点 ---")
    print(f"本轮动态均值 h̄_t = {h_bar_t:.3f}（= |R|/{remaining_station_slots}）")
    print(f"选中 reach_id = {best_rid}（动态 hk={best_hk}, Uk={best_U:.3f}）")
    print(f"本轮 coverage（残余）覆盖 reach 数 = {len(best_cov)}，新增覆盖 = {len(newly_covered)}")
    print(f"残余河段集合 R：{before_R} -> {after_R}")

# ------- 5) 最后一个站：强制放在出口 -------
selected_stations.append(outlet_reach_id)

print("\n=== 选站结束 ===")
print("选中的站点 reach_id 列表（最后一个为出口站）：")
print(selected_stations)

# （可选）看看出口站最终兜底覆盖了多少残余河段
outlet_cov_final = upstream_cache[outlet_reach_id] & set(all_reaches)  # 全网上游
# 注意：如果你想看“出口站在最后实际负责的残余部分”，应该看当前 R（此时 R 是剩余未覆盖）
print(f"\n出口站最终兜底残余覆盖河段数（|R|）= {len(R)}")

# ------- 6) 输出站点坐标 -------
station_rows = reaches_gdf.set_index("reach_id").loc[selected_stations].copy()
station_rows["station_to_node"] = station_rows["to_node"].astype(int)
station_rows["station_xy"] = station_rows["station_to_node"].apply(lambda nid: node_list[nid])

print("\n站点坐标（to_node 坐标，单位米 EPSG:32651）：")
print(station_rows[["station_to_node", "station_xy", "hk", "Gk"]])

# ------- 7) 可视化 -------
from shapely.geometry import Point
stations_gdf = gpd.GeoDataFrame(
    station_rows.drop(columns="geometry"),
    geometry=[Point(xy) for xy in station_rows["station_xy"]],
    crs=reaches_gdf.crs
)

fig, ax = plt.subplots(figsize=(7,7))
reaches_gdf.plot(ax=ax, linewidth=0.4, alpha=0.4)
stations_gdf.plot(ax=ax, markersize=50)
ax.set_title(f"Uk 选站结果（动态平均 + 每轮更新 coverage/hk，ε={eps}，最后一个为出口站）")
plt.show()


# %%



