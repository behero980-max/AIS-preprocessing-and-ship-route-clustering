
# -*- coding: utf-8 -*-
"""
AIS Trajectory Processing & Route Network Extraction
-----------------------------------------------------
- Preprocess raw AIS messages (AdvancedAISPreprocessor)
- Wavelet denoising & Douglas-Peucker compression
- Land masking using Natural Earth coastline
- Trajectory shape clustering (FAST-DTW + Spectral Clustering)
- Directed graph construction (with traffic counts)
- Edge clustering (HDBSCAN) to extract macro routes
- Visualization with direction arrows and route class colors
"""

import re
import os
import warnings
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from math import radians, sin, cos, sqrt, atan2

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
import pywt
import hdbscan
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.interpolate import interp1d
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from pyais import decode
from pyais.exceptions import InvalidNMEAMessageException, MissingMultipartMessageException

warnings.filterwarnings('ignore')

# =============================================================================
# 1. Advanced AIS Preprocessor (原样保留)
# =============================================================================
"""class AdvancedAISPreprocessor:
    LON_MIN, LON_MAX = 109.8, 110.8
    LAT_MIN, LAT_MAX = 20.0, 20.4

    MAX_SOG = 60.0
    MAX_ACC = 2.0
    MAX_ROT = 30.0

    MAX_GAP_MINUTES = 30
    MIN_DISPLACEMENT = 20.0

    INTERP_FREQ_SEC = 60

    MIN_SOG_THRESHOLD = 0.1
    MAX_IDENTICAL_MINUTES = 10

    MMSI_PATTERN = re.compile(r'^\d{9}$')

    def __init__(self, input_files: List[str]):
        self.input_files = input_files
        self.dynamic_data: Dict[int, List[Dict]] = {}
        self.static_data: Dict[int, Dict] = {}

    @staticmethod
    def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        R = 6371000.0
        phi1, phi2 = radians(lat1), radians(lat2)
        dphi = radians(lat2 - lat1)
        dlambda = radians(lon2 - lon1)
        a = sin(dphi/2)**2 + cos(phi1)*cos(phi2)*sin(dlambda/2)**2
        return R * 2 * atan2(sqrt(a), sqrt(1-a))

    @staticmethod
    def parse_tag_block_and_nmea(line: str) -> Tuple[Optional[int], str]:
        ts = None
        m = re.search(r'c:(\d+)', line)
        if m:
            ts = int(m.group(1))
        idx = line.find('!')
        if idx == -1:
            idx = line.find('$')
        if idx == -1:
            return ts, line.strip()
        return ts, line[idx:].strip()

    def _is_valid_mmsi(self, mmsi: str) -> bool:
        return bool(self.MMSI_PATTERN.match(mmsi))

    def _is_within_bbox(self, lon: float, lat: float) -> bool:
        return self.LON_MIN <= lon <= self.LON_MAX and self.LAT_MIN <= lat <= self.LAT_MAX

    def read_and_parse(self) -> None:
        for fp in self.input_files:
            with open(fp, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    unix_ts, nmea = self.parse_tag_block_and_nmea(line)
                    if unix_ts is None:
                        continue
                    try:
                        decoded = decode(nmea)
                    except (InvalidNMEAMessageException, MissingMultipartMessageException):
                        continue
                    msg_id = getattr(decoded, 'msg_type', None) or getattr(decoded, 'id', None)
                    if msg_id not in (1, 2, 3, 5, 24):
                        continue
                    mmsi = str(decoded.mmsi) if hasattr(decoded, 'mmsi') else None
                    if not mmsi or not self._is_valid_mmsi(mmsi):
                        continue
                    mmsi_int = int(mmsi)

                    if msg_id in (1, 2, 3):
                        lon = getattr(decoded, 'lon', None)
                        lat = getattr(decoded, 'lat', None)
                        sog = getattr(decoded, 'speed', None)
                        cog = getattr(decoded, 'course', None)
                        if None in (lon, lat, sog, cog):
                            continue
                        if not self._is_within_bbox(lon, lat):
                            continue
                        if sog > self.MAX_SOG:
                            continue
                        dt = datetime.utcfromtimestamp(unix_ts)
                        self.dynamic_data.setdefault(mmsi_int, []).append({
                            'timestamp': dt,
                            'lon': lon,
                            'lat': lat,
                            'sog': sog,
                            'cog': cog
                        })
                    elif msg_id in (5, 24):
                        self.static_data[mmsi_int] = {
                            'ship_type': getattr(decoded, 'ship_type', None),
                            'length': getattr(decoded, 'length', None),
                            'width': getattr(decoded, 'width', None),
                        }

    def _remove_static_noise(self, records: List[Dict]) -> List[Dict]:
        if len(records) < 2:
            return records
        for r in records:
            if r['sog'] < self.MIN_SOG_THRESHOLD:
                r['sog'] = 0.0
        compressed = []
        i = 0
        while i < len(records):
            j = i
            while j+1 < len(records):
                r1, r2 = records[j], records[j+1]
                if (r1['lon'] == r2['lon'] and r1['lat'] == r2['lat'] and
                    r1['sog'] == r2['sog'] and r1['cog'] == r2['cog']):
                    j += 1
                else:
                    break
            duration = (records[j]['timestamp'] - records[i]['timestamp']).total_seconds() / 60.0
            if duration >= self.MAX_IDENTICAL_MINUTES:
                compressed.append(records[i])
            else:
                compressed.extend(records[i:j+1])
            i = j + 1
        return compressed

    def _filter_stationary_drift(self, records: List[Dict]) -> List[Dict]:
        if len(records) < 2:
            return records
        filtered = []
        i = 0
        while i < len(records):
            j = i
            total_dist = 0.0
            while j+1 < len(records):
                if records[j+1]['sog'] > 0:
                    break
                dist = self.haversine(records[j]['lon'], records[j]['lat'],
                                      records[j+1]['lon'], records[j+1]['lat'])
                total_dist += dist
                if total_dist > self.MIN_DISPLACEMENT:
                    break
                j += 1
            if j > i and total_dist <= self.MIN_DISPLACEMENT:
                i = j + 1
            else:
                filtered.append(records[i])
                i += 1
        return filtered

    def _remove_kinematic_outliers(self, records: List[Dict]) -> List[Dict]:
        if len(records) < 3:
            return records
        cleaned = [records[0]]
        for i in range(1, len(records)-1):
            prev = cleaned[-1]
            curr = records[i]
            dt = (curr['timestamp'] - prev['timestamp']).total_seconds()
            if dt <= 0:
                continue
            dv = abs(curr['sog'] - prev['sog']) * 0.51444
            acc = dv / dt
            dcog = abs(curr['cog'] - prev['cog'])
            dcog = min(dcog, 360-dcog)
            rot = dcog / (dt / 60.0)
            if acc <= self.MAX_ACC and rot <= self.MAX_ROT:
                cleaned.append(curr)
        cleaned.append(records[-1])
        return cleaned

    def _split_into_segments(self, records: List[Dict]) -> List[List[Dict]]:
        segs, cur = [], []
        for r in records:
            if not cur:
                cur.append(r)
                continue
            gap = (r['timestamp'] - cur[-1]['timestamp']).total_seconds() / 60.0
            if gap > self.MAX_GAP_MINUTES:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = [r]
            else:
                cur.append(r)
        if len(cur) >= 2:
            segs.append(cur)
        return segs

    def _interpolate_segment(self, segment: List[Dict]) -> List[Dict]:
        if len(segment) < 2:
            return []
        start = segment[0]['timestamp']
        t_raw = [(r['timestamp'] - start).total_seconds() for r in segment]
        lons = [r['lon'] for r in segment]
        lats = [r['lat'] for r in segment]
        sogs = [r['sog'] for r in segment]
        cogs = [r['cog'] for r in segment]

        total_sec = (segment[-1]['timestamp'] - start).total_seconds()
        t_uni = np.arange(0, total_sec + self.INTERP_FREQ_SEC, self.INTERP_FREQ_SEC)

        if len(segment) >= 4:
            try:
                interp_lon = CubicSpline(t_raw, lons, extrapolate=False)
                interp_lat = CubicSpline(t_raw, lats, extrapolate=False)
                interp_sog = CubicSpline(t_raw, sogs, extrapolate=False)
            except:
                interp_lon = interp1d(t_raw, lons, kind='linear', fill_value='extrapolate')
                interp_lat = interp1d(t_raw, lats, kind='linear', fill_value='extrapolate')
                interp_sog = interp1d(t_raw, sogs, kind='linear', fill_value='extrapolate')
        else:
            interp_lon = interp1d(t_raw, lons, kind='linear', fill_value='extrapolate')
            interp_lat = interp1d(t_raw, lats, kind='linear', fill_value='extrapolate')
            interp_sog = interp1d(t_raw, sogs, kind='linear', fill_value='extrapolate')
        interp_cog = interp1d(t_raw, cogs, kind='linear', fill_value='extrapolate')

        res = []
        for t in t_uni:
            lon = float(np.clip(interp_lon(t), min(lons), max(lons)))
            lat = float(np.clip(interp_lat(t), min(lats), max(lats)))
            sog = float(np.clip(interp_sog(t), 0.0, max(sogs)))
            cog = float(interp_cog(t) % 360.0)
            res.append({
                'timestamp': start + timedelta(seconds=float(t)),
                'lon': lon, 'lat': lat, 'sog': sog, 'cog': cog
            })
        return res

    def process_trajectories(self) -> pd.DataFrame:
        all_rows = []
        print("逐船高级清洗...")
        for mmsi, recs in self.dynamic_data.items():
            if len(recs) < 2:
                continue
            recs.sort(key=lambda x: x['timestamp'])

            recs = self._remove_static_noise(recs)
            if len(recs) < 2:
                continue
            recs = self._filter_stationary_drift(recs)
            if len(recs) < 2:
                continue
            recs = self._remove_kinematic_outliers(recs)
            if len(recs) < 2:
                continue
            segs = self._split_into_segments(recs)
            for seg in segs:
                for pt in self._interpolate_segment(seg):
                    all_rows.append({
                        'MMSI': mmsi,
                        'Timestamp': pt['timestamp'],
                        'Lon': pt['lon'],
                        'Lat': pt['lat'],
                        'SOG': pt['sog'],
                        'COG': pt['cog']
                    })
        df = pd.DataFrame(all_rows)
        if not df.empty:
            df = df.sort_values(['MMSI', 'Timestamp']).reset_index(drop=True)
        print(f"清洗完成，生成 {len(df)} 个轨迹点。")
        return df

    def run(self, output_path: str) -> pd.DataFrame:
        print("Step 1/3: 读取并解析AIS报文...")
        self.read_and_parse()
        print(f"  解析完成，共 {len(self.dynamic_data)} 艘船舶的动态轨迹。")

        print("Step 2/3: 高级清洗与分段插值...")
        df = self.process_trajectories()

        print("Step 3/3: 保存结果...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"  结果已保存至: {output_path}")
        return df"""


# =============================================================================
# 2. Trajectory Pipeline with Edge Clustering (HDBSCAN)
# =============================================================================

# ======================== 2. 轨迹处理、聚类与拓扑提取 ========================
class TrajectoryPipeline:
    def __init__(self, csv_path: str):
        self.df = self._load_and_clean(csv_path)
        self.trajectories_raw = {}
        self.trajectories_filtered = {}
        self.land_polygon = None
        self.land_prepared = None

    def _load_and_clean(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        if 'mmsi' not in df.columns:
            df.rename(columns={df.columns[0]: 'mmsi', df.columns[1]: 'timestamp',
                               df.columns[2]: 'lon', df.columns[3]: 'lat'}, inplace=True)
        if df['lon'].max() > 180:
            df['lon'] = df['lon'].apply(lambda x: x - 360 if x > 180 else x)
        df = df.dropna(subset=['lon', 'lat'])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df

    @staticmethod
    def douglas_peucker(points, epsilon=0.0005):
        if len(points) <= 2:
            return points
        start, end = points[0], points[-1]
        max_dist, idx = 0, 0
        for i in range(1, len(points)-1):
            x1, y1 = start
            x2, y2 = end
            x0, y0 = points[i]
            cross = abs((x2-x1)*(y0-y1) - (x0-x1)*(y2-y1))
            base = np.hypot(x2-x1, y2-y1)
            dist = cross / base if base != 0 else 0
            if dist > max_dist:
                max_dist, idx = dist, i
        if max_dist > epsilon:
            left = TrajectoryPipeline.douglas_peucker(points[:idx+1], epsilon)
            right = TrajectoryPipeline.douglas_peucker(points[idx:], epsilon)
            return left[:-1] + right
        return [start, end]

    @staticmethod
    def wavelet_denoise(data, wavelet='db4', level=1, method='soft'):
        coeffs = pywt.wavedec(data, wavelet, level=level)
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(data)))
        coeffs_th = list(coeffs)
        for i in range(1, len(coeffs)):
            coeffs_th[i] = pywt.threshold(coeffs[i], threshold, method)
        return pywt.waverec(coeffs_th, wavelet)

    def load_coastline(self):
        print("Loading coastline data...")
        shp = shpreader.natural_earth(resolution='10m', category='physical', name='land')
        land_union = unary_union(list(shpreader.Reader(shp).geometries()))
        self.land_polygon = land_union
        self.land_prepared = prep(land_union.buffer(0.001))
        print("Coastline loaded.")

    def filter_marine_segments(self, points):
        segments, current = [], []
        for i, pt in enumerate(points):
            pt_shp = Point(pt[0], pt[1])
            if self.land_prepared.contains(pt_shp):
                if current:
                    segments.append(current)
                    current = []
                continue
            if not current:
                current.append(pt)
            else:
                prev = current[-1]
                line = LineString([(prev[0], prev[1]), (pt[0], pt[1])])
                if line.intersects(self.land_polygon):
                    segments.append(current)
                    current = [pt]
                else:
                    current.append(pt)
        if current:
            segments.append(current)
        return [seg for seg in segments if len(seg) >= 3]

    def preprocess_all(self, epsilon=0.0005):
        self.load_coastline()
        total_before, total_after = 0, 0
        print("Preprocessing trajectories...")
        for mmsi, group in self.df.groupby('mmsi'):
            group = group.sort_values('timestamp')
            points = list(zip(group['lon'], group['lat']))
            if len(points) < 3:
                continue
            total_before += len(points)
            compressed = self.douglas_peucker(points, epsilon)
            lon_arr = np.array([p[0] for p in compressed])
            lat_arr = np.array([p[1] for p in compressed])
            level = min(2, len(lon_arr)//4)
            if level >= 1:
                lon_den = self.wavelet_denoise(lon_arr, level=level)
                lat_den = self.wavelet_denoise(lat_arr, level=level)
                min_len = min(len(lon_den), len(lat_den))
                denoised = list(zip(lon_den[:min_len], lat_den[:min_len]))
            else:
                denoised = compressed
            total_after += len(denoised)
            self.trajectories_raw[mmsi] = denoised
            marine_segments = self.filter_marine_segments(denoised)
            if marine_segments:
                self.trajectories_filtered[mmsi] = marine_segments
        print(f"Compression: {total_before} → {total_after} points ({total_after/total_before*100:.1f}%)")
        print(f"Valid trajectories after land filtering: {len(self.trajectories_filtered)}")

    # ------------------ FAST-DTW + 谱聚类（轨迹形状聚类）------------------
    def _resample_trajectory(self, points, num_points=100):
        if len(points) < 2:
            return points
        points = np.array(points)
        dists = np.cumsum(np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1)))
        dists = np.insert(dists, 0, 0)
        t = np.linspace(0, dists[-1], num_points)
        fx = interp1d(dists, points[:, 0], kind='linear')
        fy = interp1d(dists, points[:, 1], kind='linear')
        return np.column_stack((fx(t), fy(t)))

    def cluster_by_dtw_spectral_auto(self, min_clusters=2, max_clusters=8, 
                                      output_img='clusters_spectral_auto.png',
                                      direction_weight=0.4,
                                      force_recompute=False):
        """
        自动选择最佳簇数（基于轮廓系数），融合方向特征。
        如果已存在 fused_distance_matrix.npy 且 force_recompute=False，则直接加载。
        """
        if not self.trajectories_filtered:
            raise RuntimeError("No filtered trajectories. Run preprocess_all() first.")

        # 定义保存文件路径
        matrix_file = 'fused_distance_matrix.npy'
        meta_file = 'traj_metadata.npz'

        # 尝试加载已保存的矩阵和元数据
        if not force_recompute and os.path.exists(matrix_file) and os.path.exists(meta_file):
            print("发现已保存的距离矩阵，正在加载...")
            fused_dist = np.load(matrix_file)
            meta = np.load(meta_file, allow_pickle=True)
            traj_list = meta['traj_list']
            mmsi_list = meta['mmsi_list']
            directions = meta['directions']
            n = len(traj_list)
            print(f"加载完成，轨迹数量: {n}")
        else:
            # 正常计算（原有代码）
            print("未找到已保存的矩阵，开始计算 FAST-DTW 距离...")
            traj_list = []
            mmsi_list = []
            directions = []

            for mmsi, segments in self.trajectories_filtered.items():
                all_pts = [pt for seg in segments for pt in seg]
                if len(all_pts) < 3:
                    continue
                traj = self._resample_trajectory(all_pts, num_points=100)
                traj_list.append(traj)
                mmsi_list.append(mmsi)
                start = np.array(all_pts[0])
                end = np.array(all_pts[-1])
                delta = end - start
                angle = np.degrees(np.arctan2(delta[1], delta[0]))
                angle = angle if angle >= 0 else angle + 360
                directions.append(angle)

            n = len(traj_list)
            if n < 2:
                print("轨迹不足，无法聚类")
                return {}

            # 计算 DTW 距离矩阵
            print("计算 FAST-DTW 距离矩阵...")
            dtw_dist = np.zeros((n, n))
            for i in range(n):
                for j in range(i+1, n):
                    distance, _ = fastdtw(traj_list[i], traj_list[j], dist=euclidean)
                    dtw_dist[i, j] = distance
                    dtw_dist[j, i] = distance
            if dtw_dist.max() > 0:
                dtw_dist = dtw_dist / dtw_dist.max()

            # 方向距离矩阵
            dir_dist = np.zeros((n, n))
            for i in range(n):
                for j in range(i+1, n):
                    diff = abs(directions[i] - directions[j])
                    diff = min(diff, 360 - diff)
                    dir_dist[i, j] = diff / 180.0
                    dir_dist[j, i] = dir_dist[i, j]

            # 融合距离
            fused_dist = (1 - direction_weight) * dtw_dist + direction_weight * dir_dist

            # 保存矩阵及元数据
            np.save(matrix_file, fused_dist)
            np.savez(meta_file, traj_list=traj_list, mmsi_list=mmsi_list, directions=directions)
            print(f"距离矩阵已保存至 {matrix_file}，元数据保存至 {meta_file}")

        # ========== 以下是统一的后续处理（聚类 + 可视化 + 保存 GeoJSON）==========
        sigma = np.std(fused_dist) if np.std(fused_dist) > 0 else 1.0
        similarity = np.exp(- (fused_dist ** 2) / (2 * sigma ** 2))

        # 自动选择最佳簇数（使用 fused_dist 而不是 similarity）
        from sklearn.metrics import silhouette_score
        best_n = min_clusters
        best_score = -1
        for k in range(min_clusters, min(max_clusters, n)+1):
            clustering = SpectralClustering(n_clusters=k, affinity='precomputed',
                                            random_state=42, assign_labels='kmeans')
            labels = clustering.fit_predict(similarity)
            if len(set(labels)) < 2:
                continue
            score = silhouette_score(fused_dist, labels, metric='precomputed')
            if score > best_score:
                best_score = score
                best_n = k
        print(f"最佳簇数: {best_n}, 轮廓系数: {best_score:.3f}")

        # 使用最佳簇数重新聚类
        clustering = SpectralClustering(n_clusters=best_n, affinity='precomputed',
                                        random_state=42, assign_labels='kmeans')
        labels = clustering.fit_predict(similarity)
        mmsi_to_label = dict(zip(mmsi_list, labels))

        # 可视化与保存 GeoJSON（调用已有辅助方法）
        self._visualize_clusters(mmsi_to_label, best_n, output_img)
        self._save_cluster_geojson(mmsi_to_label)

        return mmsi_to_label

    def _visualize_clusters(self, mmsi_to_label, n_clusters, output_img):
        """内部可视化函数（与原版类似，略作简化）"""
        # 代码与原 cluster_by_dtw_spectral 中的可视化部分相同，此处省略以节省篇幅
        # 实际使用时请复制原可视化代码
        pass

    def _save_cluster_geojson(self, mmsi_to_label):
        """保存带簇标签的 GeoJSON"""
        rows = []
        colors = plt.cm.tab10.colors  # 使用更多颜色
        for mmsi, segments in self.trajectories_filtered.items():
            label = mmsi_to_label.get(mmsi, -1)
            color = colors[label % len(colors)] if label >= 0 else '#999999'
            for seg_idx, seg in enumerate(segments):
                if len(seg) < 2:
                    continue
                line = LineString([(lon, lat) for lon, lat in seg])
                rows.append({'geometry': line, 'mmsi': mmsi, 'cluster': int(label),
                             'color': color, 'seg_id': f"{mmsi}_{seg_idx}"})
        gdf = gpd.GeoDataFrame(rows, crs='EPSG:4326')
        gdf.to_file('trajectories_clustered_by_dtw.geojson', driver='GeoJSON')
        print("带簇标签的 GeoJSON 已保存")

    # ------------------ 有向图构建 ------------------
    def build_directed_graph_with_labels(self, mmsi_to_label):
        """
        构建有向图，同时记录每条边上经过的所有船舶的簇标签列表。
        返回的图中，边的属性包含：
            - count: 总通过次数
            - labels: 字典 {cluster_label: 通过次数}
            - dominant_label: 出现次数最多的簇标签
        """
        G = nx.DiGraph()
        for mmsi, segments in self.trajectories_filtered.items():
            if mmsi not in mmsi_to_label:
                continue
            ship_label = mmsi_to_label[mmsi]
            for seg in segments:
                for i in range(1, len(seg)):
                    lon_prev, lat_prev = seg[i-1]
                    lon_curr, lat_curr = seg[i]
                    node_prev = (round(lon_prev, 6), round(lat_prev, 6))
                    node_curr = (round(lon_curr, 6), round(lat_curr, 6))
                    G.add_node(node_prev, lon=lon_prev, lat=lat_prev)
                    G.add_node(node_curr, lon=lon_curr, lat=lat_curr)
                    # 更新边的统计
                    if G.has_edge(node_prev, node_curr):
                        edge_data = G[node_prev][node_curr]
                        edge_data['count'] += 1
                        # 更新标签计数
                        if ship_label in edge_data['labels']:
                            edge_data['labels'][ship_label] += 1
                        else:
                            edge_data['labels'][ship_label] = 1
                        # 重新计算 dominant_label
                        edge_data['dominant_label'] = max(edge_data['labels'], key=edge_data['labels'].get)
                    else:
                        G.add_edge(node_prev, node_curr, count=1,
                                   labels={ship_label: 1},
                                   dominant_label=ship_label)
        print(f"有向图构建完成（带标签）：{G.number_of_nodes()} 节点，{G.number_of_edges()} 有向边")
        return G

    # ------------------ HDBSCAN 有向拓扑简化------------------
    def simplify_topology_directed_improved(self, G_raw, min_cluster_size=4, min_samples=2,
                                             cluster_selection_epsilon=0.0005, min_flow=2):
        """
        更保守的 HDBSCAN 参数（减小簇大小、epsilon），减少节点过度合并。
        简化后的边继承 dominant_label，用于后续按颜色绘制。
        """
        nodes = list(G_raw.nodes())
        if len(nodes) == 0:
            return nx.DiGraph()
        coords = np.array([[G_raw.nodes[n]['lon'], G_raw.nodes[n]['lat']] for n in nodes])
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                    min_samples=min_samples,
                                    cluster_selection_epsilon=cluster_selection_epsilon,
                                    metric='euclidean')
        labels = clusterer.fit_predict(coords)

        node_to_label = {}
        for i, node in enumerate(nodes):
            if labels[i] == -1:
                node_to_label[node] = f"noise_{node}"
            else:
                node_to_label[node] = str(labels[i])

        # 计算每个簇的质心
        H = nx.DiGraph()
        cluster_centers = {}
        for node, label_key in node_to_label.items():
            cluster_centers.setdefault(label_key, []).append(node)

        for key, node_list in cluster_centers.items():
            lon_mean = np.mean([G_raw.nodes[n]['lon'] for n in node_list])
            lat_mean = np.mean([G_raw.nodes[n]['lat'] for n in node_list])
            is_noise = key.startswith('noise_')
            H.add_node(key, lon=lon_mean, lat=lat_mean, is_noise=is_noise)

        # 合并边：累计 count 和 labels 字典，并确定 dominant_label
        for u, v, data in G_raw.edges(data=True):
            label_u = node_to_label.get(u)
            label_v = node_to_label.get(v)
            if label_u == label_v:
                continue
            count = data.get('count', 1)
            labels_dict = data.get('labels', {})
            if H.has_edge(label_u, label_v):
                existing = H[label_u][label_v]
                existing['count'] += count
                # 合并标签计数
                for lbl, cnt in labels_dict.items():
                    existing['labels'][lbl] = existing['labels'].get(lbl, 0) + cnt
                # 重新计算 dominant_label
                existing['dominant_label'] = max(existing['labels'], key=existing['labels'].get)
            else:
                H.add_edge(label_u, label_v, count=count,
                           labels=labels_dict.copy(),
                           dominant_label=max(labels_dict, key=labels_dict.get) if labels_dict else None)

        # 剪枝
        edges_to_remove = [(u, v) for u, v, d in H.edges(data=True) if d.get('count', 0) < min_flow]
        H.remove_edges_from(edges_to_remove)
        H.remove_nodes_from(list(nx.isolates(H)))
        print(f"简化后有向图：{H.number_of_nodes()} 节点，{H.number_of_edges()} 有向边")
        return H

    # ------------------ 导出与可视化 ------------------
    def export_directed_graph_colored(self, G, basename='route_topology_colored'):
        """导出有向边时附带 dominant_label 及其颜色"""
        import matplotlib.colors as mcolors
        edge_rows = []
        # 预计算每个标签的颜色（为保持与可视化一致，同样使用 tab20）
        labels_set = set()
        for _, _, data in G.edges(data=True):
            lbl = data.get('dominant_label')
            if lbl is not None:
                labels_set.add(lbl)
        cmap = plt.cm.tab20
        label_to_color = {lbl: cmap(i % 20) for i, lbl in enumerate(sorted(labels_set))}

        for u, v, data in G.edges(data=True):
            lon_u, lat_u = G.nodes[u]['lon'], G.nodes[u]['lat']
            lon_v, lat_v = G.nodes[v]['lon'], G.nodes[v]['lat']
            line = LineString([(lon_u, lat_u), (lon_v, lat_v)])
            lbl = data.get('dominant_label')
            color_hex = mcolors.to_hex(label_to_color.get(lbl, 'gray'))
            edge_rows.append({
                'geometry': line,
                'count': data.get('count', 1),
                'dominant_label': lbl,
                'color': color_hex,
                'source': str(u),
                'target': str(v)
            })
        gdf_edges = gpd.GeoDataFrame(edge_rows, crs='EPSG:4326')
        gdf_edges.to_file(f'{basename}_edges.geojson', driver='GeoJSON')
        print(f"导出带颜色的有向边 GeoJSON: {basename}_edges.geojson")

        # 节点导出（不变）
        node_rows = [{'geometry': Point(data['lon'], data['lat']),
                      'node_id': str(node), 'is_noise': data.get('is_noise', False)}
                     for node, data in G.nodes(data=True)]
        gdf_nodes = gpd.GeoDataFrame(node_rows, crs='EPSG:4326')
        gdf_nodes.to_file(f'{basename}_nodes.geojson', driver='GeoJSON')
        print(f"导出节点 GeoJSON: {basename}_nodes.geojson")

    def plot_directed_topology_colored(self, G, ax=None, figsize=(12,10), title="Colored Directed Route Network"):
        """根据边的 dominant_label 使用不同颜色绘制有向边"""
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        pos = {node: (data['lon'], data['lat']) for node, data in G.nodes(data=True)}

        # 获取所有 dominant_label 并分配颜色
        labels_set = set()
        for _, _, data in G.edges(data=True):
            lbl = data.get('dominant_label')
            if lbl is not None:
                labels_set.add(lbl)
        # 使用 tab20 或自定义颜色
        cmap = plt.cm.tab20
        label_to_color = {lbl: cmap(i % 20) for i, lbl in enumerate(sorted(labels_set))}

        for u, v, data in G.edges(data=True):
            lbl = data.get('dominant_label')
            color = label_to_color.get(lbl, 'gray')
            flow = data.get('count', 1)
            lw = 1 + 0.5 * np.log(flow + 1)
            arrow = FancyArrowPatch(pos[u], pos[v],
                                    arrowstyle='->', color=color,
                                    linewidth=lw, alpha=0.8,
                                    connectionstyle='arc3,rad=0.1')
            ax.add_patch(arrow)

        # 绘制节点
        node_colors = ['gray' if G.nodes[n].get('is_noise', False) else 'black' for n in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_size=20, node_color=node_colors, ax=ax)
        ax.set_title(title)
        ax.set_aspect('equal')
        plt.tight_layout()
        plt.show()

    # ------------------ 全流程 ------------------
    def run_full_directed_pipeline_improved(self, n_clusters=None, min_flow=2, direction_weight=0.4):
        self.preprocess_all()
        # 聚类方法会自动检测并加载已保存的矩阵
        if n_clusters is not None:
            mmsi_to_label = self.cluster_by_dtw_spectral_manual(n_clusters=n_clusters, 
                                                                direction_weight=direction_weight)
        else:
            mmsi_to_label = self.cluster_by_dtw_spectral_auto(direction_weight=direction_weight,
                                                              force_recompute=False)  # 不强制重算
        if not mmsi_to_label:
            print("聚类失败，退出")
            return
        # 2. 构建带标签的有向图
        G_raw = self.build_directed_graph_with_labels(mmsi_to_label)
        # 3. 更严格的 HDBSCAN 简化（参数更小）
        G_simple = self.simplify_topology_directed_improved(G_raw, 
                                                            min_cluster_size=4,
                                                            min_samples=2,
                                                            cluster_selection_epsilon=0.0005,
                                                            min_flow=min_flow)
        # 4. 导出带颜色的 GeoJSON
        self.export_directed_graph_colored(G_simple, basename='route_topology_colored')
        # 5. 绘制带颜色的有向图
        self.plot_directed_topology_colored(G_simple, title="Colored Route Network (by dominant label)")
        return G_simple


# ======================== 3. 主程序（直接运行示例）=======================
if __name__ == "__main__":
    # 原始 AIS 文件列表（请根据实际路径修改）
    """input_files = [
        r"D:\Datalog_a20190101_02\datalog\Datalog_20190101.txt",
        r"D:\Datalog_a20190101_02\datalog\Datalog_20190102.txt"
    ]"""
    output_csv = r"D:/ais_data/output/trajectories_cleaned.csv"

    # 步骤1：清洗原始 AIS 数据，生成规则采样的轨迹 CSV
    """processor = AdvancedAISPreprocessor(input_files)
    # 可调整参数
    processor.MAX_GAP_MINUTES = 20
    processor.MIN_DISPLACEMENT = 20.0
    processor.MAX_ACC = 1.8
    df_cleaned = processor.run(output_csv)
    print("清洗后的轨迹点数:", len(df_cleaned))"""

    # 步骤2：轨迹形状聚类（FAST-DTW + 谱聚类）+ 有向航路拓扑（HDBSCAN）
    pipeline = TrajectoryPipeline(output_csv)
    final_graph = pipeline.run_full_directed_pipeline_improved(min_flow=2, direction_weight=0.4)
    print("全部处理完成！")

