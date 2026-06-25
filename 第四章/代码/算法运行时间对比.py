# %%
# %%
import geopandas as gpd
import numpy as np
import random
import time
import math
import itertools
import pandas as pd
from collections import defaultdict
from shapely.geometry import Point

import warnings
warnings.filterwarnings('ignore')

# ==========================================================
# 1. 初始化与读取数据
# ==========================================================
fp = r"E:\Python\Anaconda\envs\shenduxuexi\Lib\site-packages\geatpy\mystudy\MyReplication\A_pLAN\script\实验2\data-result\赣江河流_清洗后_内部交点手工切线后.shp"
reaches_gdf = gpd.read_file(fp)

if "reach_id" not in reaches_gdf.columns:
    reaches_gdf["reach_id"] = np.arange(len(reaches_gdf))
reach_ids = reaches_gdf["reach_id"].astype(int).tolist()

def round_coord(pt, nd=6):
    return (round(pt.x, nd), round(pt.y, nd))

start_points, end_points = [], []
for geom in reaches_gdf.geometry:
    coords = list(geom.coords)
    start_points.append(Point(coords[0]))
    end_points.append(Point(coords[-1]))

node_dict, next_node_id = {}, 0
from_nodes, to_nodes = [], []
for s_pt, e_pt in zip(start_points, end_points):
    s_coord, e_coord = round_coord(s_pt), round_coord(e_pt)
    if s_coord not in node_dict:
        node_dict[s_coord] = next_node_id
        next_node_id += 1
    from_nodes.append(node_dict[s_coord])
    if e_coord not in node_dict:
        node_dict[e_coord] = next_node_id
        next_node_id += 1
    to_nodes.append(node_dict[e_coord])

reach_from_node, reach_to_node, reach_length = {}, {}, {}
for idx, row in reaches_gdf.iterrows():
    rid = int(row["reach_id"])
    reach_from_node[rid] = from_nodes[idx]
    reach_to_node[rid] = to_nodes[idx]
    reach_length[rid] = float(row.geometry.length)

node_to_in_reaches = defaultdict(list)
for rid, node_down in reach_to_node.items():
    node_to_in_reaches[node_down].append(rid)

def get_upstream_reaches(reach_id):
    reach_id = int(reach_id)
    visited = set()
    stack = [reach_id]
    while stack:
        cur_rid = stack.pop()
        if cur_rid in visited: continue
        visited.add(cur_rid)
        up_node = reach_from_node[cur_rid]
        for up_rid in node_to_in_reaches.get(up_node, []):
            if up_rid not in visited:
                stack.append(up_rid)
    return visited

upstream_cache = {rid: get_upstream_reaches(rid) for rid in reach_ids}
h0 = len(reach_ids)
G0 = float(sum(reach_length.values()))
Gk_dict = {rid: sum(reach_length[r] for r in ups) for rid, ups in upstream_cache.items()}
outlet_reach = max(Gk_dict, key=Gk_dict.get)
candidate_reaches = [rid for rid in reach_ids if rid != outlet_reach]

# ==========================================================
# 2. 算法核心组件: Filtering & GA
# ==========================================================
EPS = 3  # 根据要求，站点数量为3

def build_filtered_search_space(eps, mesh_size, is_F=False):
    eta_bar = (G0 / eps) if is_F else (h0 / eps)
    filtered_pools = []
    covered_reaches = set()
    avail_cands = set(candidate_reaches)
    
    for step in range(eps - 1):
        uk_list = []
        for rid in avail_cands:
            cov = upstream_cache[rid] - covered_reaches
            eta_k = sum(reach_length[r] for r in cov) if is_F else len(cov)
            uk = abs(eta_k - eta_bar)
            uk_list.append((rid, uk, cov))
        uk_list.sort(key=lambda x: x[1])
        top_n_rids = [item[0] for item in uk_list[:mesh_size]]
        filtered_pools.append(top_n_rids)
        best_cov = uk_list[0][2]
        covered_reaches.update(best_cov)
        avail_cands -= best_cov
    return filtered_pools

def decode_individual(individual):
    return [int(x) for x in individual] + [outlet_reach]

def evaluate_individual(individual, obj='E'):
    stations = decode_individual(individual)
    covered = set()
    val_list = []
    total = G0 if obj == 'F' else h0
    
    for rid in stations:
        cov = upstream_cache[rid] - covered
        vk = sum(reach_length[r] for r in cov) if obj == 'F' else len(cov)
        val_list.append(vk)
        covered |= cov
        
    obj_val = 0.0
    for vk in val_list:
        if vk > 0:
            obj_val += vk * math.log2(vk)
    return obj_val / total

def repair_individual(individual, f_space, mode='hybrid'):
    repaired, used = list(individual), set()
    for i in range(len(repaired)):
        gene = repaired[i]
        if mode == 'hybrid':
            while gene in used or gene == outlet_reach or gene not in f_space[i]:
                gene = random.choice(f_space[i])
        else:
            while gene in used or gene == outlet_reach or gene not in candidate_reaches:
                gene = random.choice(candidate_reaches)
        repaired[i] = gene
        used.add(gene)
    return repaired

def create_individual(f_space, mode='hybrid'):
    if mode == 'hybrid':
        ind = [random.choice(pool) for pool in f_space]
    else:
        ind = random.sample(candidate_reaches, EPS - 1)
    return repair_individual(ind, f_space, mode)

def crossover(p1, p2, f_space, mode='hybrid', cx_rate=0.8):
    if random.random() > cx_rate: return p1.copy(), p2.copy()
    union_genes = list(set(p1 + p2))
    num_genes = len(p1)
    def create_union_child():
        smpl = random.sample(union_genes, min(num_genes, len(union_genes)))
        if mode == 'pure': return smpl
        child, unassigned, avail_slots = [-1]*num_genes, [], set(range(num_genes))
        for g in smpl:
            placed = False
            for s in list(avail_slots):
                if g in f_space[s]:
                    child[s] = g; avail_slots.remove(s); placed = True; break
            if not placed: unassigned.append(g)
        for g in unassigned:
            if avail_slots: child[avail_slots.pop()] = g
        return child
    return repair_individual(create_union_child(), f_space, mode), repair_individual(create_union_child(), f_space, mode)

def mutate(ind, f_space, mode='hybrid', mut_rate=0.15):
    child = ind.copy()
    for i in range(len(child)):
        if random.random() < mut_rate:
            pool = f_space[i] if mode == 'hybrid' else candidate_reaches
            avail = list(set(pool) - {child[i]})
            if avail: child[i] = random.choice(avail)
    return repair_individual(child, f_space, mode)

def run_ga_to_global_optimum(target_val, obj='E', mode='hybrid', mesh_size=None, pop_size=150):
    start_t = time.process_time()  
    f_space = build_filtered_search_space(EPS, mesh_size, obj=='F') if mode=='hybrid' else []
    
    pop = [create_individual(f_space, mode) for _ in range(pop_size)]
    best_val = float('inf')
    g = 1
    
    while True:
        fits = [evaluate_individual(ind, obj) for ind in pop]
        current_best = min(fits)
        
        if current_best < best_val:
            best_val = current_best
            
        # 只要找到了误差极其微小即可视作触碰到了该全空间最优解
        if abs(best_val - target_val) <= 1e-6:
            return str(g), time.process_time() - start_t
            
        # 安全断路器：如果10000次迭代依然无法找到全空间唯一最优解
        # 说明该网格过滤将理论最优的节点排除到了解空间之外（即产生了理论不可达）
        if g >= 10000:
            return ">10000(网格受限导致物理不可达)", time.process_time() - start_t
            
        elites = [pop[i].copy() for i in np.argsort(fits)[:2]]
        new_pop = elites.copy()
        while len(new_pop) < pop_size:
            p1 = min(random.sample(pop, 3), key=lambda x: evaluate_individual(x, obj)).copy()
            p2 = min(random.sample(pop, 3), key=lambda x: evaluate_individual(x, obj)).copy()
            c1, c2 = crossover(p1, p2, f_space, mode)
            new_pop.extend([mutate(c1, f_space, mode), mutate(c2, f_space, mode)])
        pop = new_pop[:pop_size]
        g += 1

# ==========================================================
# 3. 执行实验 (EPS=3)
# ==========================================================
results = []
print(f"开始执行站点数量为 {EPS} 的算法对比...\n")

print("> 1. 执行枚举算法，计算该条件的全局最优解...")
all_combs = list(itertools.combinations(candidate_reaches, EPS - 1))
opt_val_E = float('inf')
opt_val_F = float('inf')

enum_start = time.process_time()
for comb in all_combs:
    val_E = evaluate_individual(comb, 'E')
    if val_E < opt_val_E: opt_val_E = val_E
    
    val_F = evaluate_individual(comb, 'F')
    if val_F < opt_val_F: opt_val_F = val_F
    
print(f"枚举完成! (耗时 {time.process_time() - enum_start:.2f}s) | 全局理论最有解: 最小化E={opt_val_E:.6f}, 最小化F={opt_val_F:.6f}\n")

print("> 2. 强制要求遗传算法死等寻找全局最优解的迭代次数与CPU Time（设置上限10000）...")

for mesh in [10, 15, 20]:
    gen_E, t_E = run_ga_to_global_optimum(opt_val_E, obj='E', mode='hybrid', mesh_size=mesh)
    gen_F, t_F = run_ga_to_global_optimum(opt_val_F, obj='F', mode='hybrid', mesh_size=mesh)
    
    results.append({
        '算法': '遗传算法耦合过滤算法',
        '网格尺寸': str(mesh),
        '目标_E_迭代与耗时': f"{gen_E}次 ({t_E:.2f}s)",
        '目标_F_迭代与耗时': f"{gen_F}次 ({t_F:.2f}s)"
    })

gen_E_pure, t_E_pure = run_ga_to_global_optimum(opt_val_E, obj='E', mode='pure')
gen_F_pure, t_F_pure = run_ga_to_global_optimum(opt_val_F, obj='F', mode='pure')
results.append({
    '算法': '纯遗传算法',
    '网格尺寸': '-',
    '目标_E_迭代与耗时': f"{gen_E_pure}次 ({t_E_pure:.2f}s)",
    '目标_F_迭代与耗时': f"{gen_F_pure}次 ({t_F_pure:.2f}s)"
})


# ==========================================================
# 4. 打印格式化表格
# ==========================================================
df = pd.DataFrame(results)

table_html = """
<table border="1" style="text-align: center; border-collapse: collapse;">
  <tr>
    <th>算法</th>
    <th>网格尺寸(n)</th>
    <th>必须匹配最小E: 代数(CPU耗时)</th>
    <th>必须匹配最小F: 代数(CPU耗时)</th>
  </tr>
"""

for r in results:
    table_html += f"<tr><td>{r['算法']}</td><td>{r['网格尺寸']}</td>"
    table_html += f"<td>{r['目标_E_迭代与耗时']}</td><td>{r['目标_F_迭代与耗时']}</td></tr>"
table_html += "</table>"

from IPython.display import HTML, display
display(HTML(table_html))

print("\n" + "="*115)
print(f"{'算法':<14} | {'网格尺寸':<8} | {'必须匹配E: 限定达到全局解的迭代(CPU时)':<35} | {'必须匹配F: 限定达到全局解的迭代(CPU时)':<35}")
print("-" * 115)
for r in results:
    print(f"{r['算法']:<14} | {r['网格尺寸']:<12} | {r['目标_E_迭代与耗时']:<41} | {r['目标_F_迭代与耗时']:<35}")
print("="*115)



