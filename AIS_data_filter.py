import re
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from math import radians, sin, cos, sqrt, atan2

import numpy as np
import pandas as pd
from pyais import decode
from pyais.exceptions import InvalidNMEAMessageException, MissingMultipartMessageException
from scipy.interpolate import CubicSpline, interp1d


class AdvancedAISPreprocessor:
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
        return df


if __name__ == "__main__":
    input_files = [
        r"D:\Datalog_a20190101_02\datalog\Datalog_20190101.txt",
        r"D:\Datalog_a20190101_02\datalog\Datalog_20190102.txt"
    ]
    output_file = r"D:/ais_data/output/trajectories_cleaned.csv"

    processor = AdvancedAISPreprocessor(input_files)
    processor.MIN_SOG_THRESHOLD = 0.1
    processor.MAX_IDENTICAL_MINUTES = 10
    processor.MIN_DISPLACEMENT = 20.0
    processor.MAX_ACC = 1.8
    processor.MAX_ROT = 30.0
    processor.MAX_GAP_MINUTES = 20

    df = processor.run(output_file)
    print(df.head())