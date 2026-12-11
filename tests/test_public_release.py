import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.generate_fake_shenzhen_poi_sample import generate
from scripts.run_demo import execute_cell, load_notebook, validate_fixtures


def test_synthetic_fixture_schema_and_privacy_markers():
    clean, scored = validate_fixtures()
    assert len(clean) == len(scored) == 100000
    assert clean["photos_url"].str.startswith("https://example.invalid/").all()
    assert clean["wgslng"].between(113.7, 114.7).all()
    assert clean["wgslat"].between(22.3, 22.9).all()
    assert clean["adname"].nunique() >= 9


def test_generator_is_deterministic_without_roads():
    a, sa = generate(100, 42, None, False)
    b, sb = generate(100, 42, None, False)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(sa, sb)


def test_notebooks_have_no_embedded_outputs():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                assert cell["outputs"] == []
                assert cell["execution_count"] is None
                compile("".join(cell["source"]), str(path), "exec")


def test_public_raster():
    with rasterio.open(ROOT / "data/public_assets/shenzhen_s2_2025_demo_40m.tif") as src:
        assert src.crs.to_epsg() == 32649
        assert src.descriptions == ("B2", "B3", "B4", "B8")
        rgb = src.read((3, 2, 1), out_shape=(3, 64, 128))
        assert np.isfinite(rgb).all()
        assert np.count_nonzero(rgb) > 0


def test_osm_roads_are_readable():
    import geopandas as gpd
    roads = gpd.read_file(gzip.decompress((ROOT / "data/public_assets/shenzhen_osm_roads.geojson.gz").read_bytes()))
    assert len(roads) > 1000
    assert roads.crs.to_epsg() == 4326
    assert {"highway", "geometry"} <= set(roads.columns)


def test_llm_prompt_and_parser_with_mock_response(monkeypatch):
    from types import SimpleNamespace

    def fake_chat(**kwargs):
        assert kwargs["format"] == "json"
        assert "CBD definition" in kwargs["messages"][0]["content"]
        return {"message": {"content": json.dumps({
            "function_type": "finance", "cbd_relevance": 4.5,
            "is_core_cbd_function": True, "reason": "Financial office within a business district",
        })}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=fake_chat))
    notebook, ns = load_notebook("shenzhen_POI_llm_analysis.ipynb")
    for index in [1, 2, 4, 5]:
        execute_cell(notebook, index, ns)
    row = pd.Series({"id": "FAKE_SZ25_TEST", "name": "Synthetic Bank", "address": "Synthetic business district",
                    "category_l1": "Financial services", "category_l2": "Bank", "category_l3": "Bank", "type": "Bank"})
    result = ns["score_one_poi_with_ollama"](row)
    assert result["llm_cbd_relevance"] == 4.5
    assert result["llm_function_type"] == "finance"
    assert result["llm_is_core_cbd_function"] is True
