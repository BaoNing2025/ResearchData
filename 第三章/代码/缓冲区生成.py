# %%
from shapely.geometry import LineString, MultiLineString
from shapely.ops import substring
import geopandas as gpd

# 读取合并后的上游河段数据
combined_gdf = gpd.read_file('../data/测试点的上游段.shp')

# 转换为 UTM 坐标系 (EPSG:32650)
combined_gdf_utm = combined_gdf.to_crs(epsg=32650)

# 为每条线段生成向两侧扩展5000米的平头缓冲区
combined_gdf_utm['buffer'] = combined_gdf_utm.geometry.buffer(5000)

# 删除原始的 geometry 列，只保留 buffer 列作为几何
buffer_gdf = combined_gdf_utm.drop(columns='geometry')

# 设置 buffer 列为新的几何列
buffer_gdf = gpd.GeoDataFrame(buffer_gdf, geometry='buffer', crs=combined_gdf_utm.crs)

# 将缓冲区转换为 EPSG:4326 坐标系
buffer_gdf_4326 = buffer_gdf.to_crs(epsg=4326)

# 保存为 Shapefile，保留属性字段
buffer_gdf_4326.to_file('../data/测试点的缓冲区.shp', encoding='utf-8')

print("已成功生成缓冲区并保存为 Shapefile，坐标系为 EPSG:4326，且保留原始属性。")



