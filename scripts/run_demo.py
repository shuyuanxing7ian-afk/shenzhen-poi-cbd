"""Run the public synthetic POI-to-CBD workflow from a fresh checkout, offline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.generate_fake_shenzhen_poi_sample import LLM_COLUMNS, POI_COLUMNS

CLEAN = "shenzhen_POI_cleaning.ipynb"
GRAPH = "shenzhen_CBD_poi_graph_identification_step1_3_graph_clean.ipynb"
AOI = "shenzhen_CBD_road_constrained_AOI_generation_local_polygonize.ipynb"


def execute_cell(notebook, index, namespace):
    cell = notebook["cells"][index]
    if cell["cell_type"] != "code":
        return
    source = "".join(cell["source"])
    exec(compile(source, f"{namespace['__file__']}:cell-{index}", "exec"), namespace)


def load_notebook(filename):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    namespace = {"__name__": "__demo__", "__file__": filename, "display": lambda *args, **kwargs: None}
    return notebook, namespace


def validate_fixtures():
    directory = ROOT / "data/sample_public"
    clean = pd.read_csv(directory / "sz_2025_poi_fake_sample.csv.gz", encoding="utf-8-sig")
    scored = pd.read_csv(directory / "shenzhen_poi_llm_scored_fake_sample.csv.gz", encoding="utf-8-sig")
    if list(clean.columns) != POI_COLUMNS or list(scored.columns) != POI_COLUMNS + LLM_COLUMNS:
        raise ValueError("Synthetic fixture schema mismatch")
    if not clean["id"].is_unique or not clean["id"].str.startswith("FAKE_SZ25_").all():
        raise ValueError("Only uniquely identified synthetic records are allowed")
    if not clean["id"].equals(scored["id"]):
        raise ValueError("Synthetic fixture IDs do not match")
    pd.testing.assert_frame_equal(clean, scored[POI_COLUMNS])
    if not scored["llm_cbd_relevance"].between(0, 5).all():
        raise ValueError("Invalid pseudo relevance scores")
    return clean, scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cores", type=int, default=4, help="Top-ranked cores processed in demo mode")
    parser.add_argument("--paper-parameters", action="store_true", help="Keep original core threshold; no demo core cap")
    parser.add_argument("--transformer", action="store_true", help="Enable masked-context Transformer; requires PyTorch")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-train-centers", type=int, default=60000)
    args = parser.parse_args()
    if args.max_cores < 1 or args.epochs < 1 or args.max_train_centers < 2:
        parser.error("Core, epoch, and training sample counts must be positive")
    os.chdir(ROOT)
    started = time.perf_counter()
    clean_fixture, scored_fixture = validate_fixtures()
    out = Path("outputs/demo")
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Reverse the documented schema mapping to exercise the original raw cleaner.
    raw = clean_fixture.drop(columns="has_business_area").rename(columns={
        "category_l1": "\u5927\u7c7b", "category_l2": "\u4e2d\u7c7b", "category_l3": "\u5c0f\u7c7b",
    })
    raw.to_csv(raw_dir / "synthetic_input.csv", index=False, encoding="utf-8-sig")
    notebook, ns = load_notebook(CLEAN)
    for index in [1, 2, 3, 4, 5]:
        execute_cell(notebook, index, ns)
    cleaned = pd.read_csv(out / "cleaned_poi.csv", low_memory=False)
    if cleaned.empty:
        raise ValueError("Cleaner returned no POIs")
    # Fixtures are pseudo labels, never represented as fresh LLM inference.
    scored = cleaned.merge(scored_fixture[["id", *LLM_COLUMNS]], on="id", how="left", validate="one_to_one")
    if scored[LLM_COLUMNS].isna().any().any():
        raise ValueError("A cleaned POI has no synthetic semantic fixture")
    scored.to_csv(out / "scored_poi.csv", index=False, encoding="utf-8-sig")

    notebook, ns = load_notebook(GRAPH)
    for index in [1, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20]:
        execute_cell(notebook, index, ns)
        if index == 1:
            ns["USE_TRANSFORMER_BOUNDARY_FOR_STEP6"] = args.transformer
            ns["TRANSFORMER_EPOCHS"] = args.epochs
            ns["TRANSFORMER_MAX_TRAIN_CENTERS"] = args.max_train_centers
            if not args.paper_parameters:
                ns["MIXED_CORE_EFFECTIVE_FUNCTION_Q"] = 0.35
        if index == 8:
            selected = ns["selected_cores"]
            if selected.empty:
                raise ValueError("No cores passed the current selection thresholds")
            if not args.paper_parameters:
                selected = selected.head(args.max_cores).copy()
            selected["selected_core_rank"] = np.arange(1, len(selected) + 1)
            selected.to_csv(ns["SELECTED_CORE_PATH"], index=False, encoding="utf-8-sig")
            ns["selected_cores"] = selected
    core_count = len(ns["selected_cores"])
    boundary_path = ns["ACTIVE_STEP6_BOUNDARY_POI_PATH"]
    boundary_count = len(pd.read_csv(boundary_path))

    notebook, aoi_ns = load_notebook(AOI)
    for index, cell in enumerate(notebook["cells"]):
        execute_cell(notebook, index, aoi_ns)
        if index == 2:
            aoi_ns["BOUNDARY_POI_PATH"] = boundary_path.resolve()
    aois = aoi_ns["aoi_gdf"]
    if len(aois) != core_count or not aois.geometry.is_valid.all() or (aois.area <= 0).any():
        raise ValueError("Invalid or missing AOI geometries")
    with rasterio.open(aoi_ns["TIF_PATH"]) as src, rasterio.open(aoi_ns["AOI_MASK_TIF_PATH"]) as mask:
        image_info = {"width": src.width, "height": src.height, "pixel_size_m": list(src.res),
                      "dtype": list(src.dtypes), "resampling": "none"}
        if src.transform != mask.transform or src.crs != mask.crs or src.shape != mask.shape:
            raise ValueError("AOI mask is not aligned to the input raster")
        rgb = src.read(aoi_ns["RGB_BANDS"], masked=True)
        valid = aoi_ns["compute_valid_mask"](rgb, treat_zero_as_invalid=True)
        values = mask.read(1)
        invalid_overlay_pixels = int(np.count_nonzero((values > 0) & ~valid))
        if invalid_overlay_pixels:
            raise ValueError("AOI mask overlaps invalid imagery")
        if set(np.unique(values)) - {0} != set(aois["selected_core_rank"].astype(int)):
            raise ValueError("An AOI is missing from the raster mask")
    versions = {name: importlib.metadata.version(name) for name in [
        "numpy", "pandas", "scipy", "scikit-learn", "geopandas", "rasterio", "shapely", "networkx", "pyogrio", "pyproj",
    ]}
    import shapely
    versions["GDAL"] = rasterio.__gdal_version__
    versions["GEOS"] = shapely.geos_version_string
    if args.transformer:
        import torch
        versions["torch"] = torch.__version__
    report = {
        "synthetic_only": True, "input_rows": len(clean_fixture), "cleaned_rows": len(cleaned),
        "semantic_mode": "deterministic pseudo-label fixture, not LLM inference",
        "profile": "paper-parameters" if args.paper_parameters else "demo",
        "demo_override": None if args.paper_parameters else {"MIXED_CORE_EFFECTIVE_FUNCTION_Q": 0.35, "max_cores": args.max_cores},
        "transformer_enabled": args.transformer, "epochs": args.epochs if args.transformer else None,
        "max_train_centers": args.max_train_centers if args.transformer else None,
        "python_version": platform.python_version(), "platform": platform.system(),
        "selected_core_count": core_count, "boundary_poi_count": boundary_count, "aoi_count": len(aois),
        "invalid_overlay_pixels": invalid_overlay_pixels,
        "imagery": image_info,
        "elapsed_seconds": round(time.perf_counter() - started, 2), "versions": versions,
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Results: outputs/demo/aoi; report: outputs/demo/run_report.json")


if __name__ == "__main__":
    main()
