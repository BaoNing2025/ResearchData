# %%
import geopandas as gpd

# 读取河流矢量数据（Shapefile）
river_gdf = gpd.read_file('../data/最新赣江河流.shp')

# 检查河流数据的坐标参考系（CRS）
original_crs = river_gdf.crs
print(f"原始坐标参考系: {original_crs}")

# 转换河流数据为投影坐标系（例如UTM Zone 50N）
if river_gdf.crs.is_geographic:
    river_gdf = river_gdf.to_crs(epsg=32650)
    print(f"已转换坐标参考系为UTM Zone 50N: {river_gdf.crs}")

# 设置统一的缓冲区大小为5000米
buffer_distance = 5000

# 为所有河流段创建5000米的缓冲区
print(f"正在为所有河流生成 {buffer_distance} 米的缓冲区...")
buffer_gdf = river_gdf.copy()  # 复制原始GeoDataFrame
buffer_gdf['geometry'] = buffer_gdf.geometry.buffer(buffer_distance)

# 合并所有缓冲区为一个单一的几何对象
merged_buffer = buffer_gdf.unary_union

# 将合并后的缓冲区转换为GeoDataFrame
merged_buffer_gdf = gpd.GeoDataFrame(geometry=[merged_buffer], crs=buffer_gdf.crs)

# 将缓冲区结果转换回原始坐标系
merged_buffer_gdf = merged_buffer_gdf.to_crs(original_crs)
print(f"已将合并后的缓冲区转换回原始坐标参考系: {merged_buffer_gdf.crs}")

# 可选：将缓冲区结果保存到Shapefile
merged_buffer_gdf.to_file('../data/赣江河流统一缓冲区.shp')

print("已成功创建、合并、转换并保存河流沿线的缓冲区。")



