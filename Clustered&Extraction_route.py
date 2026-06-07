"""
AIS Trajectory Processing Pipeline
----------------------------------
- Data loading & coordinate normalization
- Douglas-Peucker compression & wavelet denoising
- Land filtering with coastline buffer
- K‑Means clustering & comparative visualization
- Raw route graph construction
- HDBSCAN‑based topological simplification
- Export to GeoJSON / GraphML
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import geopandas as gpd
import pywt
import hdbscan
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings('ignore')


class TrajectoryPipeline:
    def __init__(self, csv_path: str):
        self.df = self._load_and_clean(csv_path)
        self.trajectories_raw = {}
        self.trajectories_filtered = {}
        self.land_polygon = None
        self.land_prepared = None

    # ---------- 1. Data I/O ----------
    def _load_and_clean(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()
        if 'mmsi' not in df.columns:
            df.rename(columns={
                df.columns[0]: 'mmsi',
                df.columns[1]: 'timestamp',
                df.columns[2]: 'lon',
                df.columns[3]: 'lat'
            }, inplace=True)
        if df['lon'].max() > 180:
            df['lon'] = df['lon'].apply(lambda x: x - 360 if x > 180 else x)
        df = df.dropna(subset=['lon', 'lat'])
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df

    # ---------- 2. Trajectory Compression & Denoising ----------
    @staticmethod
    def douglas_peucker(points, epsilon=0.0005):
        if len(points) <= 2:
            return points
        start, end = points[0], points[-1]
        max_dist, idx = 0, 0
        for i in range(1, len(points) - 1):
            x1, y1 = start
            x2, y2 = end
            x0, y0 = points[i]
            cross = abs((x2 - x1) * (y0 - y1) - (x0 - x1) * (y2 - y1))
            base = np.hypot(x2 - x1, y2 - y1)
            dist = cross / base if base != 0 else 0
            if dist > max_dist:
                max_dist, idx = dist, i
        if max_dist > epsilon:
            left = TrajectoryPipeline.douglas_peucker(points[:idx + 1], epsilon)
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

    # ---------- 3. Coastline & Land Filtering ----------
    def load_coastline(self):
        print("Loading coastline data (10m)...")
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

    # ---------- 4. Main Preprocessing ----------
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
            level = min(2, len(lon_arr) // 4)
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

    # ---------- 5. Clustering & Visualization ----------
    def cluster_and_visualize(self, n_clusters=3, output_img='clusters.png'):
        if not self.trajectories_filtered:
            raise RuntimeError("No filtered trajectories. Run preprocess_all() first.")
        mmsi_list, avg_lon, avg_lat = [], [], []
        for mmsi, segments in self.trajectories_filtered.items():
            all_points = [pt for seg in segments for pt in seg]
            mmsi_list.append(mmsi)
            avg_lon.append(np.mean([p[0] for p in all_points]))
            avg_lat.append(np.mean([p[1] for p in all_points]))
        X = np.column_stack((avg_lon, avg_lat))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        mmsi_to_label = dict(zip(mmsi_list, labels))

        # Visualization
        all_points_flat = [pt for segs in self.trajectories_filtered.values() for seg in segs for pt in seg]
        lons = [p[0] for p in all_points_flat]
        lats = [p[1] for p in all_points_flat]
        margin = 0.05
        extent = [min(lons)-margin, max(lons)+margin, min(lats)-margin, max(lats)+margin]

        fig = plt.figure(figsize=(12, 10), dpi=300)
        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN.with_scale('10m'), facecolor='aliceblue')
        ax.add_feature(cfeature.LAND.with_scale('10m'), facecolor='lightgray', edgecolor='black', linewidth=0.2)
        ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.5)

        # Sample raw trajectories (first 10)
        for i, (mmsi, pts) in enumerate(self.trajectories_raw.items()):
            if i >= 10:
                break
            ax.scatter([p[0] for p in pts], [p[1] for p in pts],
                       color='red', s=2, alpha=0.5, transform=ccrs.PlateCarree(),
                       label='Raw (sample)' if i == 0 else "")

        colors = ['#d7191c', '#2b83ba', '#abdda4', '#fdae61']
        cluster_legend = set()
        for mmsi, segments in self.trajectories_filtered.items():
            label = mmsi_to_label[mmsi]
            color = colors[label % len(colors)]
            for seg in segments:
                lons_seg = [p[0] for p in seg]
                lats_seg = [p[1] for p in seg]
                if label not in cluster_legend:
                    ax.plot(lons_seg, lats_seg, color=color, linewidth=1.2, alpha=0.8,
                            transform=ccrs.PlateCarree(), label=f'Cluster {label}')
                    cluster_legend.add(label)
                else:
                    ax.plot(lons_seg, lats_seg, color=color, linewidth=1.2, alpha=0.8,
                            transform=ccrs.PlateCarree())

        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        ax.legend(loc='upper right', fontsize=9)
        plt.savefig(output_img, dpi=600, bbox_inches='tight', facecolor='white')
        plt.savefig(output_img.replace('.png', '.pdf'), bbox_inches='tight')
        plt.show()
        print(f"Clustering plot saved to {output_img}")

    # ---------- 6. Raw Graph Construction ----------
    def build_raw_graph(self):
        if not self.trajectories_filtered:
            raise RuntimeError("No filtered trajectories. Run preprocess_all() first.")
        G = nx.Graph()
        for mmsi, segments in self.trajectories_filtered.items():
            for seg in segments:
                for i in range(len(seg)):
                    node_id = (round(seg[i][0], 6), round(seg[i][1], 6))
                    G.add_node(node_id, lon=seg[i][0], lat=seg[i][1])
                    if i > 0:
                        prev_id = (round(seg[i-1][0], 6), round(seg[i-1][1], 6))
                        dist = np.hypot(seg[i][0]-seg[i-1][0], seg[i][1]-seg[i-1][1])
                        if G.has_edge(prev_id, node_id):
                            G[prev_id][node_id]['weight'] += 1
                        else:
                            G.add_edge(prev_id, node_id, weight=1, length=dist)
        print(f"Raw graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # ---------- 7. Topological Simplification (HDBSCAN) ----------
    @staticmethod
    def simplify_topology(G, min_cluster_size=8, min_samples=3, cluster_selection_epsilon=0.0008, min_weight=2):
        # Spatial clustering of nodes
        coords = np.array([[G.nodes[n]['lon'], G.nodes[n]['lat']] for n in G.nodes])
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=cluster_selection_epsilon,
            metric='euclidean'
        )
        labels = clusterer.fit_predict(coords)
        node_to_label = dict(zip(G.nodes(), labels))

        # Build simplified graph
        H = nx.Graph()
        cluster_centers = {}
        for node, label in node_to_label.items():
            key = label if label != -1 else f"noise_{node}"
            cluster_centers.setdefault(key, []).append(node)
        for key, nodes in cluster_centers.items():
            lons = [G.nodes[n]['lon'] for n in nodes]
            lats = [G.nodes[n]['lat'] for n in nodes]
            H.add_node(key, lon=np.mean(lons), lat=np.mean(lats))

        for u, v, data in G.edges(data=True):
            label_u = node_to_label[u]
            label_v = node_to_label[v]
            if label_u == -1:
                label_u = f"noise_{u}"
            if label_v == -1:
                label_v = f"noise_{v}"
            if label_u == label_v:
                continue
            w = data.get('weight', 1)
            if H.has_edge(label_u, label_v):
                H[label_u][label_v]['weight'] += w
            else:
                H.add_edge(label_u, label_v, weight=w)

        # Edge pruning
        edges_to_remove = [(u, v) for u, v, d in H.edges(data=True) if d.get('weight', 0) < min_weight]
        H.remove_edges_from(edges_to_remove)
        H.remove_nodes_from(list(nx.isolates(H)))
        print(f"Simplified graph: {H.number_of_nodes()} nodes, {H.number_of_edges()} edges")
        return H

    # ---------- 8. Export ----------
    @staticmethod
    def export_graph(G, basename='route_network'):
        # Edges GeoJSON
        rows = []
        for u, v, data in G.edges(data=True):
            line = LineString([(G.nodes[u]['lon'], G.nodes[u]['lat']),
                               (G.nodes[v]['lon'], G.nodes[v]['lat'])])
            rows.append({'geometry': line, 'weight': data.get('weight', 1)})
        gdf_edges = gpd.GeoDataFrame(rows, crs='EPSG:4326')
        gdf_edges.to_file(f'{basename}_edges.geojson', driver='GeoJSON')
        print(f"Exported: {basename}_edges.geojson")

        # Nodes GeoJSON
        nodes_rows = [{'geometry': Point(data['lon'], data['lat'])} for _, data in G.nodes(data=True)]
        gdf_nodes = gpd.GeoDataFrame(nodes_rows, crs='EPSG:4326')
        gdf_nodes.to_file(f'{basename}_nodes.geojson', driver='GeoJSON')
        print(f"Exported: {basename}_nodes.geojson")

        # GraphML
        H = nx.Graph()
        for u, v, data in G.edges(data=True):
            u_str, v_str = str(u), str(v)
            H.add_edge(u_str, v_str, **data)
            H.nodes[u_str]['lon'] = G.nodes[u]['lon']
            H.nodes[u_str]['lat'] = G.nodes[u]['lat']
            H.nodes[v_str]['lon'] = G.nodes[v]['lon']
            H.nodes[v_str]['lat'] = G.nodes[v]['lat']
        nx.write_graphml(H, f'{basename}.graphml')
        print(f"Exported: {basename}.graphml")

    # ---------- 9. Full Pipeline ----------
    def run_full_pipeline(self, do_clustering=True, do_graph_export=True, n_clusters=3):
        self.preprocess_all()
        if do_clustering:
            self.cluster_and_visualize(n_clusters=n_clusters)
        if do_graph_export:
            G_raw = self.build_raw_graph()
            G_final = self.simplify_topology(G_raw)
            self.export_graph(G_final, basename='route_topology_final')


# ========== Example Usage ==========
if __name__ == "__main__":
    input_csv = r'D:\ais_data\output\trajectories_cleaned_filtered.csv'
    pipeline = TrajectoryPipeline(input_csv)

    # Optionally adjust HDBSCAN parameters via direct call:
    # G_raw = pipeline.build_raw_graph()
    # G_final = pipeline.simplify_topology(G_raw, min_cluster_size=5, min_weight=3)

    pipeline.run_full_pipeline(do_clustering=True, do_graph_export=True, n_clusters=3)