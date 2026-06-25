# %%
# ==========================================================
# Cell 1 : GA实验环境初始化
# ==========================================================

import geopandas as gpd
import numpy as np
import random
import time
import math
import matplotlib.pyplot as plt

from shapely.geometry import Point

plt.rcParams['font.sans-serif'] = ['STSong']
plt.rcParams['axes.unicode_minus'] = False


# ========================
# 数据路径
# ========================

DATA_DIR = "../../data-result/"

river_fp = DATA_DIR + "赣江河流_清洗后_内部交点手工切线后.shp"


# ========================
# 读取河网
# ========================

reaches_gdf = gpd.read_file(river_fp)

print("===== 河网读取完成 =====")
print("reach 数:", len(reaches_gdf))
print("CRS:", reaches_gdf.crs)
print("字段列表:", list(reaches_gdf.columns))


# ========================
# 基本变量
# ========================

if "reach_id" not in reaches_gdf.columns:
    reaches_gdf["reach_id"] = np.arange(len(reaches_gdf))

reach_ids = reaches_gdf["reach_id"].astype(int).tolist()

n_reach = len(reach_ids)

print("候选 reach 数:", n_reach)


# ========================
# GA参数（后面会用）
# ========================

EPS_LIST = [15]   # 站点数量列表
EPS = EPS_LIST[0]           # 设一个初始全局变量

# 根据 EPS 动态获取参数: 种群大小(pop), 迭代代数(gen), 变异率(mut)
def get_ga_params(eps):
    """
    随着站点数量增大 -> 搜索空间呈指数级膨胀 -> GA需要更多的探索(变异)和进化规模
    :return: (POP_SIZE, N_GENERATIONS, MUT_RATE)
    """
    if eps <= 10:
        return 150, 200, 0.12
    elif eps <= 20:
        return 200, 300, 0.14
    elif eps <= 30:
        return 250, 400, 0.16
    else:
        return 300, 500, 0.18

# 初始加载时展示默认的第一组参数
POP_SIZE, N_GENERATIONS, MUT_RATE = get_ga_params(EPS)
CROSS_RATE = 0.8  # 交叉概率保持稳定


print("\nGA 动态参数演示 (以 ε={} 为例):".format(EPS))
print("站点数量尝试序列 ε =", EPS_LIST)
print("种群大小 =", POP_SIZE)
print("迭代代数 =", N_GENERATIONS)
print("变异率 =", MUT_RATE)

# %%
# ==========================================================
# Cell 2 : GA基础缓存构建（与Uk算法保持完全一致）
# ==========================================================

from collections import defaultdict
import pickle

print("开始构建 GA 所需基础索引 ...")

# ----------------------------------------------------------
# 1. 从几何端点重建拓扑（与 Uk notebook 保持一致）
# ----------------------------------------------------------

def round_coord(pt, nd=6):
    """
    消除浮点误差
    将坐标标准化为 tuple
    """
    return (round(pt.x, nd), round(pt.y, nd))

start_points = []
end_points = []

for geom in reaches_gdf.geometry:
    coords = list(geom.coords)
    start_points.append(Point(coords[0]))
    end_points.append(Point(coords[-1]))

reaches_gdf["start_pt"] = start_points
reaches_gdf["end_pt"] = end_points

node_dict = {}
node_list = []
next_node_id = 0

from_nodes = []
to_nodes = []

for _, row in reaches_gdf.iterrows():
    s_coord = round_coord(row["start_pt"])
    e_coord = round_coord(row["end_pt"])

    if s_coord not in node_dict:
        node_dict[s_coord] = next_node_id
        node_list.append(s_coord)
        next_node_id += 1

    from_nodes.append(node_dict[s_coord])

    if e_coord not in node_dict:
        node_dict[e_coord] = next_node_id
        node_list.append(e_coord)
        next_node_id += 1

    to_nodes.append(node_dict[e_coord])

reaches_gdf["from_node"] = from_nodes
reaches_gdf["to_node"] = to_nodes

print("几何端点拓扑重建完成")
print("node 数 =", len(node_list))

# ----------------------------------------------------------
# 2. 构建 reach -> node / length 映射
# ----------------------------------------------------------

reach_from_node = {}
reach_to_node = {}
reach_length = {}

for _, row in reaches_gdf.iterrows():
    rid = int(row["reach_id"])
    reach_from_node[rid] = int(row["from_node"])
    reach_to_node[rid] = int(row["to_node"])
    reach_length[rid] = float(row.geometry.length)

print("reach -> node / length 映射完成")

# ----------------------------------------------------------
# 3. 构建 node -> incoming reaches
#    含义：所有以该 node 为下游端点的 reach
# ----------------------------------------------------------

node_to_in_reaches = defaultdict(list)

for rid, node_down in reach_to_node.items():
    node_to_in_reaches[node_down].append(rid)

print("node -> incoming reaches 索引完成")

# ----------------------------------------------------------
# 4. 论文一致版 upstream tracing
#    注意：从 reach 本身开始，经其 from_node 往上游追踪
# ----------------------------------------------------------

def get_upstream_reaches(reach_id, include_self=True):
    """
    返回某条 reach 的所有 upstream reaches（论文一致版）
    """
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

# ----------------------------------------------------------
# 5. 预计算 upstream_cache（GA 后面评估 fitness 要反复调用）
# ----------------------------------------------------------

print("开始预计算 upstream_cache ...")

upstream_cache = {}
for rid in reach_ids:
    upstream_cache[rid] = get_upstream_reaches(rid, include_self=True)

print("upstream_cache 构建完成")

# ----------------------------------------------------------
# 6. 预计算静态 hk / Gk
# ----------------------------------------------------------

hk_dict = {}
Gk_dict = {}

for rid, ups in upstream_cache.items():
    hk_dict[rid] = len(ups)
    Gk_dict[rid] = sum(reach_length[r] for r in ups)

# ----------------------------------------------------------
# 7. 全网统计量（与 Uk notebook 保持一致）
# ----------------------------------------------------------

h0 = len(reach_ids)
G0 = float(sum(reach_length.values()))

print("\n===== 全网统计 =====")
print("h0 =", h0)
print("G0 =", round(G0, 2))

print("\n===== hk / Gk 统计（用于核对） =====")
print("hk min =", min(hk_dict.values()))
print("hk max =", max(hk_dict.values()))
print("hk mean =", round(np.mean(list(hk_dict.values())), 2))

print("Gk min =", round(min(Gk_dict.values()), 2))
print("Gk max =", round(max(Gk_dict.values()), 2))
print("Gk mean =", round(np.mean(list(Gk_dict.values())), 2))

# ----------------------------------------------------------
# 8. 识别 outlet reach
#    这里沿用 Uk notebook 的口径：Gk 最大的 reach
# ----------------------------------------------------------

outlet_reach = max(Gk_dict, key=Gk_dict.get)

print("\n===== outlet 识别 =====")
print("outlet reach =", outlet_reach)
print("outlet hk =", hk_dict[outlet_reach])
print("outlet Gk =", round(Gk_dict[outlet_reach], 2))


# ----------------------------------------------------------
# 9. 生成 GA 候选池
# ----------------------------------------------------------

candidate_reaches = [rid for rid in reach_ids if rid != outlet_reach]

print("\n===== GA候选池 =====")
print("总候选数（不含 outlet）=", len(candidate_reaches))
print("固定 outlet =", outlet_reach)

# ----------------------------------------------------------
# 10. 保存缓存（后面 cell 可直接复用）
# ----------------------------------------------------------

ga_cache = {
    "reach_from_node": reach_from_node,
    "reach_to_node": reach_to_node,
    "reach_length": reach_length,
    "node_to_in_reaches": node_to_in_reaches,
    "upstream_cache": upstream_cache,
    "hk_dict": hk_dict,
    "Gk_dict": Gk_dict,
    "h0": h0,
    "G0": G0,
    "outlet_reach": outlet_reach,
    "candidate_reaches": candidate_reaches,
}

cache_fp = DATA_DIR + "GA_precompute_cache.pkl"
with open(cache_fp, "wb") as f:
    pickle.dump(ga_cache, f)

print("\n缓存已保存：", cache_fp)


# %%
# ==========================================================
# Cell 3 : GA 的 fitness 函数（真实 F 目标函数版）
# ==========================================================

import math

def decode_individual(individual):
    """
    将 GA 个体解码为完整站点集合
    个体只编码 EPS-1 个普通站点，最后补上固定 outlet
    """
    individual = [int(x) for x in individual]
    stations = individual + [outlet_reach]
    return stations


def evaluate_individual(individual, return_details=False):
    """
    评价一个个体的适应度（目标：最小化真实 F）

    真实 F 定义：
        F = (1 / G0) * sum( Gk * log2(hk) )

    其中：
    - hk 为第 k 个站点的 exclusive coverage 覆盖的 reach 数
    - Gk 为第 k 个站点的 exclusive coverage 覆盖长度
    - G0 为全网总长度

    参数
    ----
    individual : list[int]
        长度为 EPS-1 的 reach_id 列表（不含 outlet）
    return_details : bool
        是否返回每个站点的 coverage / hk / Gk 等细节

    返回
    ----
    F_value : float
        真实 F 值
    """
    stations = decode_individual(individual)

    covered = set()
    hk_list = []
    Gk_list = []
    coverage_list = []

    # 按个体给定顺序逐站计算 exclusive coverage
    for rid in stations:
        cov = upstream_cache[rid] - covered
        hk_cur = len(cov)
        Gk_cur = sum(reach_length[r] for r in cov)

        hk_list.append(hk_cur)
        Gk_list.append(Gk_cur)
        coverage_list.append(cov)

        covered |= cov

    # 真实 F：hk=0 时该项按 0 处理
    F_value = 0.0
    for hk, Gk in zip(hk_list, Gk_list):
        if hk > 0:
            F_value += Gk * math.log2(hk)

    F_value = F_value / G0

    if return_details:
        return {
            "fitness": F_value,              # 为兼容后续 GA 框架，仍保留 fitness 键
            "F_value": F_value,
            "stations": stations,
            "hk_list": hk_list,
            "Gk_list": Gk_list,
            "coverage_list": coverage_list,
            "covered_count": len(covered),
            "uncovered_count": h0 - len(covered),
        }

    return F_value


# ----------------------------------------------------------
# 个体合法性检查
# ----------------------------------------------------------

def is_valid_individual(individual):
    """
    检查个体是否合法：
    - 长度为 EPS-1
    - 不重复
    - 不包含 outlet
    - 都来自 candidate_reaches
    """
    if len(individual) != EPS - 1:
        return False

    if len(set(individual)) != len(individual):
        return False

    if outlet_reach in individual:
        return False

    if not set(individual).issubset(set(candidate_reaches)):
        return False

    return True


# ----------------------------------------------------------
# 随机初始化一个合法个体
# ----------------------------------------------------------

def create_individual():
    """
    从 candidate_reaches 中随机抽取 EPS-1 个 reach
    """
    individual = random.sample(candidate_reaches, EPS - 1)
    return individual


# ----------------------------------------------------------
# 简单测试
# ----------------------------------------------------------
EPS = EPS_LIST[0]  # 测试时先用第一个
test_individual = create_individual()

print("===== 真实 F 目标函数测试 =====")
print(f"当前测试站点数量 ε: {EPS}")
print("测试个体是否合法：", is_valid_individual(test_individual))

test_result = evaluate_individual(test_individual, return_details=True)

print("F =", round(test_result["F_value"], 6))
print("完整站点数 =", len(test_result["stations"]))
print("hk_list =", test_result["hk_list"])
print("Gk_list =", [round(x, 2) for x in test_result["Gk_list"]])
print("已覆盖 reach 数 =", test_result["covered_count"])
print("未覆盖 reach 数 =", test_result["uncovered_count"])


# %%
# ==========================================================
# Cell 4 : GA 操作器（真实 E 目标函数版）
# ==========================================================

def create_population(pop_size=POP_SIZE):
    """
    初始化种群
    每个个体长度为 EPS-1，不含 outlet
    """
    population = [create_individual() for _ in range(pop_size)]
    return population


def tournament_selection(population, k=3):
    """
    锦标赛选择（最小化真实 E）
    从种群中随机抽 k 个，返回 E 最小的个体副本
    """
    competitors = random.sample(population, k)
    best = min(competitors, key=evaluate_individual)
    return best.copy()


def repair_individual(individual):
    """
    修复个体：
    - 去重
    - 去除 outlet
    - 长度补足到 EPS-1
    """
    repaired = []
    used = set()

    for gene in individual:
        gene = int(gene)

        if gene == outlet_reach:
            continue
        if gene in used:
            continue
        if gene not in candidate_reaches:
            continue

        repaired.append(gene)
        used.add(gene)

    # 长度不足时随机补齐
    need = (EPS - 1) - len(repaired)
    if need > 0:
        remain_pool = list(set(candidate_reaches) - set(repaired))
        repaired.extend(random.sample(remain_pool, need))

    return repaired


def crossover(parent1, parent2, cross_rate=CROSS_RATE):
    """
    集合型个体的简单交叉：
    - 若不交叉，则直接返回拷贝
    - 若交叉，则做单点交叉后 repair
    """
    p1 = parent1.copy()
    p2 = parent2.copy()

    if random.random() > cross_rate:
        return p1, p2

    cut = random.randint(1, EPS - 2) if EPS > 2 else 0

    child1 = p1[:cut] + p2[cut:]
    child2 = p2[:cut] + p1[cut:]

    child1 = repair_individual(child1)
    child2 = repair_individual(child2)

    return child1, child2


def mutate(individual, mut_rate=MUT_RATE):
    """
    变异：
    对每个基因位点，以一定概率替换成一个新 reach
    """
    child = individual.copy()

    for i in range(len(child)):
        if random.random() < mut_rate:
            available = list((set(candidate_reaches) - set(child)) | {child[i]})
            new_gene = random.choice(available)
            child[i] = new_gene

    child = repair_individual(child)
    return child


def get_best_individual(population):
    """
    返回当前种群中最优个体及其真实 E
    """
    best = min(population, key=evaluate_individual)
    best_fit = evaluate_individual(best)
    return best.copy(), best_fit


# ----------------------------------------------------------
# 小测试：初始化种群并做一轮选择/交叉/变异
# ----------------------------------------------------------

population = create_population(POP_SIZE)

print("===== GA 操作器测试（真实 E 版） =====")
print(f"当前测试站点数量 ε: {EPS}")
print("初始种群大小 =", len(population))

best0, best0_E = get_best_individual(population)
print("初始种群最优 E =", round(best0_E, 6))

# 选择两个父代
parent1 = tournament_selection(population, k=3)
parent2 = tournament_selection(population, k=3)

print("\n父代1是否合法：", is_valid_individual(parent1))
print("父代2是否合法：", is_valid_individual(parent2))

# 交叉
child1, child2 = crossover(parent1, parent2, cross_rate=CROSS_RATE)

print("\n子代1是否合法：", is_valid_individual(child1))
print("子代2是否合法：", is_valid_individual(child2))

# 变异
child1_mut = mutate(child1, mut_rate=MUT_RATE)

print("变异后子代是否合法：", is_valid_individual(child1_mut))
print("变异后子代 E =", round(evaluate_individual(child1_mut), 6))


# %%
# ==========================================================
# Cell 5 : 运行纯 GA 主循环（真实 F 目标函数版）
# ==========================================================

def run_ga(
    pop_size=POP_SIZE,
    n_generations=N_GENERATIONS,
    cross_rate=CROSS_RATE,
    mut_rate=MUT_RATE,
    elite_size=2,
    tournament_k=3,
    verbose=True
):
    """
    运行纯 GA
    目标：最小化真实 F
    """

    start_time = time.time()

    # 1. 初始化种群
    population = create_population(pop_size)

    best_history = []
    mean_history = []

    global_best = None
    global_best_F = float("inf")

    for gen in range(n_generations):

        # --------------------------------------------------
        # 评估当前种群
        # --------------------------------------------------
        F_list = [evaluate_individual(ind) for ind in population]

        gen_best_idx = int(np.argmin(F_list))
        gen_best = population[gen_best_idx].copy()
        gen_best_F = F_list[gen_best_idx]

        gen_mean_F = float(np.mean(F_list))

        best_history.append(gen_best_F)
        mean_history.append(gen_mean_F)

        if gen_best_F < global_best_F:
            global_best_F = gen_best_F
            global_best = gen_best.copy()

        if verbose and ((gen + 1) % 10 == 0 or gen == 0):
            print(
                f"Gen {gen+1:03d} | best F = {gen_best_F:.6f} | mean F = {gen_mean_F:.6f} | global best F = {global_best_F:.6f}"
            )

        # --------------------------------------------------
        # 精英保留
        # --------------------------------------------------
        sorted_idx = np.argsort(F_list)
        elites = [population[i].copy() for i in sorted_idx[:elite_size]]

        # --------------------------------------------------
        # 生成下一代
        # --------------------------------------------------
        new_population = elites.copy()

        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, k=tournament_k)
            parent2 = tournament_selection(population, k=tournament_k)

            child1, child2 = crossover(parent1, parent2, cross_rate=cross_rate)

            child1 = mutate(child1, mut_rate=mut_rate)
            child2 = mutate(child2, mut_rate=mut_rate)

            new_population.append(child1)

            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    elapsed_time = time.time() - start_time

    # ------------------------------------------------------
    # 最终结果整理
    # ------------------------------------------------------
    best_result = evaluate_individual(global_best, return_details=True)

    ga_result = {
        "best_individual": global_best,
        "best_F": global_best_F,
        "best_result": best_result,
        "best_history": best_history,
        "mean_history": mean_history,
        "elapsed_time": elapsed_time,
    }

    return ga_result


# %%
# ==========================================================
# Cell 6 : 循环实验 5~20 站点并汇总（目标F）
# ==========================================================

import math
import pickle
import pandas as pd
import numpy as np

ga_summaries = []

# 预先取好候选池的大小
n_candidate = len(candidate_reaches)

for eps in EPS_LIST:
    print(f"\n======================================")
    print(f" 开始实验: ε = {eps}")
    print(f"======================================")

    # 动态获取适合当前搜索空间规模的超参数
    pop_sz, n_gen, mut_r = get_ga_params(eps)
    print(f"-> 动态参数配置: Pop={pop_sz}, Gen={n_gen}, MutRate={mut_r}")

    # 动态更新全局 EPS，以便前面定义的函数能读取到新的 EPS
    global EPS
    EPS = eps

    # 运行纯 GA
    ga_result = run_ga(
        pop_size=pop_sz,
        n_generations=n_gen,
        cross_rate=CROSS_RATE,
        mut_rate=mut_r,
        elite_size=2,
        tournament_k=3,
        verbose=True
    )

    # 计算组合数规模 = C(n_candidate, EPS - 1)
    # 因为 outlet 已经固定，实际选址是在 candidate_reaches 中选 EPS - 1 个
    comb_scale = math.comb(n_candidate, EPS - 1)

    # 科学计数法格式化字符串，例如 "1.23e+15"
    comb_scale_str = f"{comb_scale:.2e}"

    summary = {
        "method": "Pure_GA_F",
        "eps": EPS,
        "best_F": ga_result["best_F"],
        "time_sec": ga_result["elapsed_time"],
        "comb_scale": comb_scale_str,           # 组合数规模
        "stations": ga_result["best_result"]["stations"],
        "hk_list": ga_result["best_result"]["hk_list"],
        "Gk_list": ga_result["best_result"]["Gk_list"],
    }

    ga_summaries.append(summary)

    print(f"-> 耗时（秒）: {round(summary['time_sec'], 3)}")
    print(f"-> 组合数规模: {comb_scale_str} (精确值: {comb_scale})")
    print(f"-> 最优 F: {round(summary['best_F'], 6)}")


# ----------------------------------------------------------
# 最终汇总输出
# ----------------------------------------------------------

ga_table = pd.DataFrame([{
    "method": s["method"],
    "eps": s["eps"],
    "best_F": round(s["best_F"], 6),
    "time_sec": round(s["time_sec"], 3),
    "comb_scale": s["comb_scale"],  # 组合数规模
} for s in ga_summaries])

print("\n===== 所有站点数实验结果汇总 =====")
display(ga_table)

# 打印所有找到的最优站点组合
print("\n===== 各站点数的最优站点组合（含 outlet） =====")
for s in ga_summaries:
    print(f"ε={s['eps']}: {s['stations']}")

# ----------------------------------------------------------
# 保存结果
# ----------------------------------------------------------
out_fp = DATA_DIR + "ga_summary_all_F.pkl"
with open(out_fp, "wb") as f:
    pickle.dump(ga_summaries, f)

print(f"\n已保存汇总结果到：{out_fp}")

# %%


# %%
# ==========================================================
# Cell 7 : 可视化 GA 选站结果 (绘制 ε=15, 目标F)
# ==========================================================

from shapely.geometry import Point

# ----------------------------------------------------------
# 1. 取出 GA 站数为 15 的最优站点组合
# ----------------------------------------------------------

top_stations_15 = None
for s in ga_summaries:
    if s["eps"] == 15:
        top_stations_15 = s["stations"]
        break

if top_stations_15 is None:
    print("未找到 ε=15 的结果，请检查前面的运行情况")
else:
    station_rows = reaches_gdf.set_index("reach_id").loc[top_stations_15].copy()

    # 用 reach 的下游端点（to_node）作为站点位置
    station_rows["station_node"] = station_rows["to_node"].astype(int)

    # 先建立 node_id -> 坐标 映射
    # 直接用每条 reach 的起终点恢复 node 坐标
    node_xy_map = {}

    for _, row in reaches_gdf.iterrows():
        geom = row.geometry
        coords = list(geom.coords)

        fn = int(row["from_node"])
        tn = int(row["to_node"])

        if fn not in node_xy_map:
            node_xy_map[fn] = coords[0]
        if tn not in node_xy_map:
            node_xy_map[tn] = coords[-1]

    # 站点坐标
    station_rows["station_xy"] = station_rows["station_node"].apply(lambda nid: node_xy_map[nid])

    # 转成点图层
    stations_gdf = gpd.GeoDataFrame(
        station_rows,
        geometry=[Point(xy) for xy in station_rows["station_xy"]],
        crs=reaches_gdf.crs
    )

    # outlet 单独图层
    outlet_gdf = stations_gdf.loc[[outlet_reach]].copy()
    normal_stations_gdf = stations_gdf.drop(index=outlet_reach, errors="ignore").copy()

    print("===== GA 站点可视化准备完成 =====")
    print("当前可视化 ε = 15")
    print("站点数量 =", len(stations_gdf))
    print("outlet reach =", outlet_reach)

    # ----------------------------------------------------------
    # 2. 可视化
    # ----------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 9))

    # 河网
    reaches_gdf.plot(
        ax=ax,
        linewidth=0.4,
        color="steelblue",
        alpha=0.45
    )

    # 普通站点
    normal_stations_gdf.plot(
        ax=ax,
        color="red",
        markersize=45,
        edgecolor="black",
        linewidth=0.5,
        label="GA stations"
    )

    # outlet 站点高亮
    outlet_gdf.plot(
        ax=ax,
        color="yellow",
        markersize=90,
        edgecolor="black",
        linewidth=0.8,
        label="Outlet station"
    )

    # 标注站点顺序（按 GA 解码顺序）
    for order, rid in enumerate(top_stations_15, start=1):
        row = stations_gdf.loc[rid]
        x, y = row.geometry.x, row.geometry.y
        ax.text(x, y, str(order), fontsize=8)

    best_f_text = [x for x in ga_summaries if x["eps"] == 15][0]["best_F"]
    ax.set_title(f"GA选站结果（真实F目标，ε=15，best_F={best_f_text:.6f}）")
    ax.legend()
    plt.show()



