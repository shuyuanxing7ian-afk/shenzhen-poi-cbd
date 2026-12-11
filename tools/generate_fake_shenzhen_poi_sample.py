"""Generate road-aware synthetic Shenzhen POI samples for public demos.

The records are fully synthetic, but their coordinates are shaped by public
Shenzhen OSM roads and by hand-authored business-district priors. The goal is
to preserve workflow behavior without publishing private POI records.
"""

from __future__ import annotations

import argparse
import gzip
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
except Exception:  # pragma: no cover - optional fallback for lightweight envs
    gpd = None


POI_COLUMNS = [
    "id",
    "name",
    "address",
    "adname",
    "business_area",
    "plongcj02",
    "platgcj02",
    "wgslng",
    "wgslat",
    "type",
    "category_l1",
    "category_l2",
    "category_l3",
    "rating",
    "photos_url",
    "updatetime",
    "has_business_area",
]

LLM_COLUMNS = [
    "llm_cbd_relevance",
    "llm_function_type",
    "llm_is_core_cbd_function",
    "llm_reason",
]


@dataclass(frozen=True)
class Area:
    district: str
    business_area: str
    lng: float
    lat: float
    major_axis_m: float
    minor_axis_m: float
    angle_deg: float
    weight: float
    cbd_level: float
    role: str


AREAS = [
    Area("福田区", "福田中心区", 114.0555, 22.5431, 2200, 1150, 87, 0.155, 1.00, "cbd_finance"),
    Area("南山区", "后海", 113.9447, 22.5148, 2100, 1050, 20, 0.130, 0.96, "cbd_mixed"),
    Area("南山区", "科技园", 113.9478, 22.5414, 2500, 1350, 7, 0.125, 0.94, "innovation"),
    Area("南山区", "前海", 113.8958, 22.5288, 2300, 1200, -24, 0.090, 0.88, "new_finance"),
    Area("罗湖区", "蔡屋围", 114.1126, 22.5427, 1800, 900, 25, 0.092, 0.91, "cbd_finance"),
    Area("罗湖区", "东门", 114.1184, 22.5488, 1750, 850, 40, 0.070, 0.74, "retail_legacy"),
    Area("宝安区", "宝安中心", 113.8830, 22.5542, 2100, 1100, -10, 0.052, 0.58, "subcenter"),
    Area("龙华区", "龙华", 114.0290, 22.6570, 2600, 1450, 80, 0.045, 0.38, "suburban"),
    Area("龙岗区", "坂田", 114.0660, 22.6320, 2600, 1450, 70, 0.038, 0.34, "suburban"),
    Area("宝安区", "沙井", 113.8250, 22.7300, 3000, 1650, 55, 0.025, 0.13, "industrial"),
    Area("光明区", "公明", 113.9300, 22.7700, 3000, 1650, 30, 0.020, 0.12, "industrial"),
    Area("坪山区", "坪山", 114.3500, 22.6900, 3200, 1700, 25, 0.020, 0.10, "industrial"),
    Area("盐田区", "盐田", 114.2450, 22.5650, 2600, 1200, 35, 0.015, 0.10, "other"),
    Area("龙岗区", "平湖", 114.1300, 22.7000, 3000, 1600, 65, 0.018, 0.13, "industrial"),
]


CATEGORY_BY_FUNCTION = {
    "finance": [
        ("金融保险服务", "银行", "商业银行", 4.8, True),
        ("金融保险服务", "证券公司", "证券营业厅", 4.7, True),
        ("金融保险服务", "保险公司", "保险公司", 4.4, True),
    ],
    "office": [
        ("商务住宅", "楼宇", "商务写字楼", 4.5, True),
        ("公司企业", "公司", "总部企业", 4.6, True),
        ("公司企业", "公司", "科技公司", 4.3, True),
    ],
    "retail_complex": [
        ("购物服务", "购物相关场所", "购物中心", 4.3, True),
        ("购物服务", "商场", "综合商场", 4.2, True),
    ],
    "hotel": [("住宿服务", "宾馆酒店", "高档酒店", 4.2, True)],
    "transport": [
        ("交通设施服务", "城市轨道交通", "地铁站", 4.1, True),
        ("交通设施服务", "交通服务相关", "公交枢纽", 3.9, True),
    ],
    "food_beverage": [
        ("餐饮服务", "中餐厅", "中餐厅", 3.4, False),
        ("餐饮服务", "咖啡厅", "咖啡厅", 3.6, False),
        ("餐饮服务", "快餐厅", "快餐厅", 3.3, False),
    ],
    "life_service": [("生活服务", "生活服务场所", "生活服务场所", 2.8, False)],
    "education": [("科教文化服务", "学校", "高等院校", 1.8, False)],
    "healthcare": [("医疗保健服务", "综合医院", "综合医院", 1.6, False)],
    "residential": [("商务住宅", "住宅区", "住宅小区", 1.1, False)],
    "industrial": [
        ("公司企业", "工厂", "工厂", 1.1, False),
        ("公司企业", "产业园区", "工业园", 1.4, False),
    ],
    "recreation": [("风景名胜", "公园广场", "城市公园", 1.0, False)],
    "other": [
        ("公共设施", "公共厕所", "公共厕所", 0.8, False),
        ("地名地址信息", "普通地名", "村庄级地名", 0.8, False),
        ("汽车服务", "停车场", "停车场", 1.1, False),
    ],
}

FUNCTION_DISTRIBUTIONS = {
    "cbd_finance": {
        "finance": 0.24,
        "office": 0.31,
        "retail_complex": 0.08,
        "hotel": 0.05,
        "transport": 0.05,
        "food_beverage": 0.10,
        "life_service": 0.05,
        "residential": 0.03,
        "healthcare": 0.02,
        "education": 0.02,
        "recreation": 0.01,
        "industrial": 0.01,
        "other": 0.03,
    },
    "cbd_mixed": {
        "finance": 0.17,
        "office": 0.31,
        "retail_complex": 0.11,
        "hotel": 0.06,
        "transport": 0.05,
        "food_beverage": 0.12,
        "life_service": 0.05,
        "residential": 0.04,
        "healthcare": 0.02,
        "education": 0.02,
        "recreation": 0.02,
        "industrial": 0.01,
        "other": 0.02,
    },
    "innovation": {
        "finance": 0.11,
        "office": 0.42,
        "retail_complex": 0.07,
        "hotel": 0.04,
        "transport": 0.05,
        "food_beverage": 0.12,
        "life_service": 0.05,
        "education": 0.04,
        "residential": 0.04,
        "healthcare": 0.02,
        "industrial": 0.01,
        "recreation": 0.01,
        "other": 0.02,
    },
    "new_finance": {
        "finance": 0.18,
        "office": 0.35,
        "retail_complex": 0.08,
        "hotel": 0.06,
        "transport": 0.06,
        "food_beverage": 0.10,
        "life_service": 0.04,
        "residential": 0.04,
        "education": 0.02,
        "healthcare": 0.02,
        "recreation": 0.02,
        "industrial": 0.01,
        "other": 0.02,
    },
    "retail_legacy": {
        "finance": 0.11,
        "office": 0.19,
        "retail_complex": 0.21,
        "hotel": 0.06,
        "transport": 0.08,
        "food_beverage": 0.17,
        "life_service": 0.07,
        "residential": 0.03,
        "healthcare": 0.02,
        "education": 0.02,
        "recreation": 0.01,
        "industrial": 0.01,
        "other": 0.02,
    },
    "subcenter": {
        "finance": 0.08,
        "office": 0.18,
        "retail_complex": 0.10,
        "hotel": 0.04,
        "transport": 0.07,
        "food_beverage": 0.16,
        "life_service": 0.10,
        "residential": 0.10,
        "education": 0.04,
        "healthcare": 0.04,
        "industrial": 0.03,
        "recreation": 0.02,
        "other": 0.04,
    },
    "suburban": {
        "finance": 0.04,
        "office": 0.10,
        "retail_complex": 0.05,
        "hotel": 0.03,
        "transport": 0.06,
        "food_beverage": 0.18,
        "life_service": 0.12,
        "residential": 0.16,
        "education": 0.06,
        "healthcare": 0.05,
        "industrial": 0.09,
        "recreation": 0.02,
        "other": 0.04,
    },
    "industrial": {
        "finance": 0.015,
        "office": 0.055,
        "retail_complex": 0.025,
        "hotel": 0.02,
        "transport": 0.055,
        "food_beverage": 0.15,
        "life_service": 0.12,
        "residential": 0.13,
        "education": 0.05,
        "healthcare": 0.04,
        "industrial": 0.26,
        "recreation": 0.02,
        "other": 0.055,
    },
    "other": {
        "finance": 0.02,
        "office": 0.05,
        "retail_complex": 0.03,
        "hotel": 0.03,
        "transport": 0.05,
        "food_beverage": 0.16,
        "life_service": 0.12,
        "residential": 0.16,
        "education": 0.04,
        "healthcare": 0.04,
        "industrial": 0.08,
        "recreation": 0.14,
        "other": 0.08,
    },
}

FUNCTION_REASON = {
    "finance": "Financial institution in a business district, strong CBD evidence",
    "office": "Office tower or business service, strong CBD evidence",
    "retail_complex": "Major retail complex supporting CBD activity",
    "hotel": "Business hotel supporting CBD activity",
    "transport": "Transport hub supporting CBD accessibility",
    "food_beverage": "Ordinary consumer service, moderate CBD support",
    "life_service": "Ordinary life service, weak CBD support",
    "education": "Education facility, weak CBD relation",
    "healthcare": "Healthcare facility, weak CBD relation",
    "residential": "Residential community, no clear CBD function evidence",
    "industrial": "Industrial or warehouse context, weak CBD relation",
    "recreation": "Recreation place, weak CBD relation",
    "other": "Ordinary place, no clear CBD function evidence",
}

SUFFIX_BY_FUNCTION = {
    "finance": ["银行", "金融中心", "证券营业部", "保险中心"],
    "office": ["国际中心", "商务大厦", "企业中心", "总部大厦", "数据科技"],
    "retail_complex": ["购物中心", "商业广场", "生活广场"],
    "hotel": ["商务酒店", "国际酒店", "精选酒店"],
    "transport": ["地铁站", "交通枢纽", "公交中心"],
    "food_beverage": ["餐厅", "咖啡", "茶餐厅"],
    "life_service": ["服务中心", "便利店", "生活馆"],
    "education": ["培训中心", "学院", "实验学校"],
    "healthcare": ["门诊部", "健康中心", "综合门诊"],
    "residential": ["花园", "家园", "公寓"],
    "industrial": ["工业园", "智造园", "物流园"],
    "recreation": ["公园", "文体广场", "绿地"],
    "other": ["服务点", "公共设施", "社区站"],
}

PREFIXES = ["深创", "星湾", "鹏城", "湾区", "海辰", "云谷", "卓景", "瑞和", "启明", "南粤"]
ROAD_NAMES = ["深南大道", "滨海大道", "科苑南路", "益田路", "金田路", "桂湾三路", "海德三道", "宝兴路", "人民南路", "龙华大道"]
KEEP_HIGHWAYS = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street"}


def meters_per_degree_lng(lat: float) -> float:
    return 111_320.0 * math.cos(math.radians(lat))


def meters_to_degrees(dx_m: float, dy_m: float, lat: float) -> tuple[float, float]:
    return dx_m / meters_per_degree_lng(lat), dy_m / 110_540.0


def rotate(dx: float, dy: float, angle_deg: float) -> tuple[float, float]:
    angle = math.radians(angle_deg)
    return dx * math.cos(angle) - dy * math.sin(angle), dx * math.sin(angle) + dy * math.cos(angle)


class RoadSampler:
    def __init__(self, road_path: Path | None, areas: Iterable[Area]) -> None:
        self.by_area: dict[str, tuple[list[object], np.ndarray]] = {}
        if road_path is None or not road_path.exists() or gpd is None:
            return
        roads = gpd.read_file(gzip.decompress(road_path.read_bytes()) if road_path.suffix == ".gz" else road_path)
        if roads.crs is not None and str(roads.crs).upper() != "EPSG:4326":
            roads = roads.to_crs("EPSG:4326")
        roads = roads[roads.geometry.notna() & ~roads.geometry.is_empty].copy()
        if "highway" in roads.columns:
            roads = roads[roads["highway"].map(self._keep_highway)]
        for area in areas:
            lng_buf, lat_buf = meters_to_degrees(area.major_axis_m * 1.25, area.major_axis_m * 1.25, area.lat)
            subset = roads.cx[
                area.lng - lng_buf : area.lng + lng_buf,
                area.lat - lat_buf : area.lat + lat_buf,
            ].copy()
            geoms: list[object] = []
            weights: list[float] = []
            for geom, length in zip(subset.geometry, subset.get("length", pd.Series(index=subset.index, dtype=float))):
                if geom is None or geom.is_empty:
                    continue
                parts = list(getattr(geom, "geoms", [geom]))
                for part in parts:
                    if part.is_empty:
                        continue
                    geoms.append(part)
                    weights.append(float(length) if pd.notna(length) and float(length) > 0 else max(float(part.length), 1e-8))
            if geoms:
                w = np.asarray(weights, dtype=float)
                self.by_area[area.business_area] = (geoms, w / w.sum())

    @staticmethod
    def _keep_highway(value: object) -> bool:
        if isinstance(value, str):
            return value in KEEP_HIGHWAYS
        if isinstance(value, (list, tuple, set)):
            return any(v in KEEP_HIGHWAYS for v in value)
        return False

    def sample(self, area: Area, rng: np.random.Generator) -> tuple[float, float] | None:
        data = self.by_area.get(area.business_area)
        if data is None:
            return None
        geoms, weights = data
        geom = geoms[int(rng.choice(len(geoms), p=weights))]
        point = geom.interpolate(float(rng.random()) * geom.length)
        jitter = rng.normal(0, 18 if area.cbd_level >= 0.7 else 28, size=2)
        dlng, dlat = meters_to_degrees(float(jitter[0]), float(jitter[1]), area.lat)
        return float(point.x + dlng), float(point.y + dlat)


def sample_ellipse(area: Area, rng: np.random.Generator) -> tuple[float, float]:
    # Mixture of dense building clusters and elongated commercial corridors.
    if rng.random() < 0.70:
        radial = abs(rng.normal(0, 0.38))
        dx = rng.normal(0, area.major_axis_m * radial)
        dy = rng.normal(0, area.minor_axis_m * radial)
    else:
        dx = rng.uniform(-area.major_axis_m, area.major_axis_m)
        dy = rng.normal(0, area.minor_axis_m * 0.18)
    dx, dy = rotate(dx, dy, area.angle_deg)
    dlng, dlat = meters_to_degrees(dx, dy, area.lat)
    return float(area.lng + dlng), float(area.lat + dlat)


def out_of_china(lng: float, lat: float) -> bool:
    return not (72.004 <= lng <= 137.8347 and 0.8293 <= lat <= 55.8271)


def transform_lat(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y
    ret += 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def transform_lng(x: float, y: float) -> float:
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y
    ret += 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lng: float, lat: float) -> tuple[float, float]:
    if out_of_china(lng, lat):
        return lng, lat
    a = 6378245.0
    ee = 0.00669342162296594323
    dlat = transform_lat(lng - 105.0, lat - 35.0)
    dlng = transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrtmagic) * math.pi)
    dlng = (dlng * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    return lng + dlng, lat + dlat


def choose_function(area: Area, rng: np.random.Generator) -> str:
    dist = FUNCTION_DISTRIBUTIONS[area.role]
    funcs = list(dist)
    weights = np.asarray([dist[f] for f in funcs], dtype=float)
    return funcs[int(rng.choice(len(funcs), p=weights / weights.sum()))]


def choose_category(function_type: str, rng: np.random.Generator) -> tuple[str, str, str, float, bool]:
    options = CATEGORY_BY_FUNCTION[function_type]
    return options[int(rng.integers(0, len(options)))]


def synthetic_name(function_type: str, area: Area, rng: random.Random) -> str:
    prefix = rng.choice(PREFIXES)
    suffix = rng.choice(SUFFIX_BY_FUNCTION[function_type])
    block = rng.choice(["", "A座", "B座", "一期", "二期", "中心店"])
    if rng.random() < 0.18 and area.cbd_level >= 0.7:
        return f"{area.business_area}{suffix}{block}"
    return f"{prefix}{suffix}{block}"


def score_record(function_type: str, core: bool, area: Area, rng: np.random.Generator) -> tuple[float, bool, str]:
    base = {
        "finance": 4.8,
        "office": 4.5,
        "retail_complex": 4.0,
        "hotel": 3.8,
        "transport": 3.7,
        "food_beverage": 2.6,
        "life_service": 2.0,
        "education": 1.4,
        "healthcare": 1.3,
        "residential": 1.0,
        "industrial": 1.0,
        "recreation": 1.1,
        "other": 0.8,
    }[function_type]
    relevance = base + (area.cbd_level - 0.5) * 1.1 + rng.normal(0, 0.22)
    relevance = round(float(np.clip(relevance, 0, 5)), 1)
    is_core = bool(core and relevance >= 4.15 and area.cbd_level >= 0.55)
    return relevance, is_core, FUNCTION_REASON[function_type]


def generate(n: int, seed: int, road_path: Path | None, road_snap: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    road_sampler = RoadSampler(road_path, AREAS) if road_snap else RoadSampler(None, AREAS)
    area_weights = np.asarray([area.weight for area in AREAS], dtype=float)
    area_weights = area_weights / area_weights.sum()

    rows = []
    scored_rows = []
    for i in range(n):
        area = AREAS[int(rng.choice(len(AREAS), p=area_weights))]
        snapped = road_sampler.sample(area, rng) if rng.random() < (0.78 if area.cbd_level >= 0.7 else 0.62) else None
        lng, lat = snapped if snapped is not None else sample_ellipse(area, rng)
        lng = float(np.clip(lng, 113.75, 114.63))
        lat = float(np.clip(lat, 22.40, 22.86))
        gcj_lng, gcj_lat = wgs84_to_gcj02(lng, lat)

        function_type = choose_function(area, rng)
        cat_l1, cat_l2, cat_l3, rating_base, core = choose_category(function_type, rng)
        name = synthetic_name(function_type, area, py_rng)
        road = py_rng.choice(ROAD_NAMES)
        address = f"{road}{int(rng.integers(1, 399))}号{area.business_area}片区"
        has_business_area = int(rng.random() < (0.83 if area.cbd_level >= 0.7 else 0.66))
        business_area = area.business_area if has_business_area else ""
        rating = round(float(np.clip(rng.normal(rating_base, 0.32), 0, 5)), 1)
        updatetime = pd.Timestamp("2025-01-01") + pd.to_timedelta(int(rng.integers(0, 180)), unit="D")
        updatetime = updatetime + pd.to_timedelta(int(rng.integers(0, 86_400)), unit="s")

        row = {
            "id": f"FAKE_SZ25_{i + 1:07d}",
            "name": name,
            "address": address,
            "adname": area.district,
            "business_area": business_area,
            "plongcj02": round(gcj_lng, 6),
            "platgcj02": round(gcj_lat, 6),
            "wgslng": round(lng, 12),
            "wgslat": round(lat, 12),
            "type": f"{cat_l1};{cat_l2};{cat_l3}",
            "category_l1": cat_l1,
            "category_l2": cat_l2,
            "category_l3": cat_l3,
            "rating": rating,
            "photos_url": f"https://example.invalid/fake-poi/{i + 1:07d}.jpg",
            "updatetime": updatetime.strftime("%Y-%m-%d %H:%M:%S"),
            "has_business_area": has_business_area,
        }
        relevance, is_core, reason = score_record(function_type, core, area, rng)
        rows.append(row)
        scored_rows.append(
            {
                **row,
                "llm_cbd_relevance": relevance,
                "llm_function_type": function_type,
                "llm_is_core_cbd_function": is_core,
                "llm_reason": reason,
            }
        )

    return pd.DataFrame(rows, columns=POI_COLUMNS), pd.DataFrame(scored_rows, columns=POI_COLUMNS + LLM_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100000, help="Number of synthetic POI rows.")
    parser.add_argument("--seed", type=int, default=20250710, help="Random seed for reproducibility.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/sample_public"), help="Directory for output CSV files.")
    parser.add_argument(
        "--road-path",
        type=Path,
        default=Path("data/public_assets/shenzhen_osm_roads.geojson.gz"),
        help="Optional public OSM road GPKG used to snap synthetic POIs to streets.",
    )
    parser.add_argument("--no-road-snap", action="store_true", help="Disable road-aware sampling.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    poi_df, scored_df = generate(args.n, args.seed, args.road_path, not args.no_road_snap)

    poi_path = args.out_dir / "sz_2025_poi_fake_sample.csv"
    scored_path = args.out_dir / "shenzhen_poi_llm_scored_fake_sample.csv"
    poi_df.to_csv(poi_path, index=False, encoding="utf-8-sig")
    scored_df.to_csv(scored_path, index=False, encoding="utf-8-sig")

    print(f"saved: {poi_path} ({len(poi_df):,} rows)")
    print(f"saved: {scored_path} ({len(scored_df):,} rows)")
    print("district counts:")
    print(poi_df["adname"].value_counts().to_string())
    print("business area counts:")
    print(poi_df["business_area"].value_counts(dropna=False).head(20).to_string())
    print("llm function counts:")
    print(scored_df["llm_function_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
