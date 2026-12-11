import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.generate_fake_shenzhen_poi_sample import generate
from scripts.run_demo import execute_cell, load_notebook, validate_fixtures
from tools.prepare_public_assets import ensure_native_image, file_sha256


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
    path = ensure_native_image()
    manifest = json.loads((ROOT / "data/public_assets/shenzhen_s2_2025_10m.tif.parts/manifest.json").read_text())
    assert file_sha256(path) == manifest["sha256"]
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 32649
        assert src.descriptions == ("B2", "B3", "B4", "B8")
        assert (src.width, src.height) == (9013, 4532)
        assert src.res == (10.0, 10.0)
        assert src.dtypes == ("float64",) * 4
        from pyproj import Transformer
        x, y = Transformer.from_crs(4326, src.crs, always_xy=True).transform(114.0555, 22.5431)
        row, col = src.index(x, y)
        rgb = src.read((3, 2, 1), window=rasterio.windows.Window(col, row, 64, 64))
        assert np.isfinite(rgb).any()
        assert np.count_nonzero(rgb) > 0


def test_corrupt_image_part_is_rejected(tmp_path):
    import hashlib
    parts = tmp_path / "shenzhen_s2_2025_10m.tif.parts"
    parts.mkdir()
    expected = b"original image content"
    digest = hashlib.sha256(expected).hexdigest()
    manifest = {"filename": "test.tif", "bytes": len(expected), "sha256": digest,
                "parts": [{"filename": "part-000.bin", "bytes": len(expected), "sha256": digest}]}
    (parts / "manifest.json").write_text(json.dumps(manifest))
    (parts / "part-000.bin").write_bytes(b"damaged image content")
    with pytest.raises(ValueError, match="Corrupt public raster part"):
        ensure_native_image(tmp_path)
    assert not (tmp_path / "test.tif").exists()
    assert not list(tmp_path.glob("image-*.tmp"))


def test_original_image_is_reassembled_exactly(tmp_path):
    import hashlib
    parts = tmp_path / "shenzhen_s2_2025_10m.tif.parts"
    parts.mkdir()
    blocks = [b"first image bytes", b"second image bytes"]
    payload = b"".join(blocks)
    manifest = {"filename": "test.tif", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "parts": []}
    for index, block in enumerate(blocks):
        name = f"part-{index:03d}.bin"
        (parts / name).write_bytes(block)
        manifest["parts"].append({"filename": name, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()})
    (parts / "manifest.json").write_text(json.dumps(manifest))
    assert ensure_native_image(tmp_path).read_bytes() == payload
    assert ensure_native_image(tmp_path).read_bytes() == payload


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
