# Continuous CBD boundary delineation through LLM-assisted semantic and spatial fusion

Research code and a **fully synthetic Shenzhen POI demonstration dataset** accompanying the manuscript with the title above.

**The private experiment POIs are not included.** This repository demonstrates that the released workflow can execute from POI records to road-constrained CBD AOIs. It does not reproduce the manuscript's quantitative results, validate CBD accuracy, or provide ground-truth CBD boundaries.

## Quick Start

Use Python 3.13. Run commands from the repository root. The default demo runs offline, without API credentials, an Ollama server, a GPU, or PyTorch.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_integrity.py
python -m pytest -q
python scripts/run_demo.py
```

The runner reads the bundled gzip-compressed CSVs directly. The original 10 m satellite TIFF is stored as byte fragments in Git and automatically reassembled with SHA-256 verification when the tests or AOI Notebook first run. No separate data download is required. Interactive HTML maps use external basemap tiles only when opened; scientific processing does not require them.

To prepare the native-resolution image explicitly:

```bash
python tools/prepare_public_assets.py
```

The assembled `data/public_assets/shenzhen_s2_2025_10m.tif` is **byte-for-byte identical to the supplied original**: 9013 x 4532 pixels, four float64 bands, 10 x 10 m pixels, approximately 217 MB. Splitting the file changes neither its spatial resolution nor its numeric precision. Allow disk space for both the committed fragments and the assembled file. No Git LFS service or external image hosting is needed.

A full Windows/Python 3.13 dependency snapshot is available as `requirements-lock-windows-py313.txt`. The portable top-level requirements are used by Linux CI; the lock records the locally tested transitive versions.

Results are written to `outputs/demo/`:

| Output | Contents |
| --- | --- |
| `cleaned_poi.csv` | POIs processed by the released cleaning functions |
| `scored_poi.csv` | Cleaned POIs joined to synthetic semantic fixtures |
| `graph/` | Semantic flags, kNN graph, candidate cores, transition scores, boundary POIs |
| `aoi/` | AOI and road-block GeoPackages, aligned TIFF mask, summaries, quicklooks, image crops |
| `run_report.json` | Input/output counts, parameter profile, versions, timing, nodata-overlap check |

The cleaner may merge synthetic name/address duplicates, so its output count can be below 100,000. This is expected and recorded in the run report.

Example from the synthetic offline run, using the original 10 m image (not a paper result):

![Synthetic workflow AOI example](docs/demo_four_panel.png)

## Main Methods

| File | Role |
| --- | --- |
| `shenzhen_POI_cleaning.ipynb` | Schema mapping, missing values, coordinate/rating checks, duplicate merging |
| `shenzhen_POI_llm_analysis.ipynb` | POI semantic prompt, structured output parsing, local Ollama scoring and caching |
| `shenzhen_CBD_poi_graph_identification_step1_3_graph_clean.ipynb` | Semantic kNN graph, core detection, radial transitions, Transformer context fusion, boundary POI selection |
| `shenzhen_CBD_road_constrained_AOI_generation_local_polygonize.ipynb` | Adaptive local road polygonization, visible-green filtering, AOI selection and export |
| `tools/shenzhen_transformer_boundary.py` | Masked-context Transformer training and boundary-score fusion |
| `tools/generate_fake_shenzhen_poi_sample.py` | Road-aware synthetic POI generator with explicit area priors |
| `scripts/run_demo.py` | Offline execution and validation of the released Notebook code cells |

Notebook outputs, execution state, and original local paths have been removed. Optional network-based cleaning maps are omitted. The notebooks use relative paths and should be opened with the repository root as the working directory. See [release notes](docs/REPRODUCIBILITY.md) for all material adaptations.

## Data

The bundled sample contains **100,000 synthetic records**, not a subsample, anonymized copy, or coordinate-jittered version of the confidential POIs.

| File | Description |
| --- | --- |
| `data/sample_public/sz_2025_poi_fake_sample.csv.gz` | Same 17-column core schema as the cleaned private input |
| `data/sample_public/shenzhen_poi_llm_scored_fake_sample.csv.gz` | Same records plus four deterministic pseudo semantic columns |
| `data/public_assets/shenzhen_osm_roads.geojson.gz` | Public OSM road geometry and required attributes in WGS84 |
| `data/public_assets/shenzhen_s2_2025_10m.tif.parts/` | Lossless byte fragments and checksums of the supplied original 10 m Sentinel-2 TIFF |

Names, addresses, IDs, timestamps, ratings and image URLs are generated. IDs start with `FAKE_SZ25_`; photo URLs use the non-resolving `example.invalid` domain. Coordinates use hand-authored Shenzhen business-area priors and public OSM roads. District labels describe generation priors, not a verified administrative spatial join. No private POI rows or private-data-derived distribution estimates were used to generate the sample.

The `llm_*` columns are **pseudo labels, not actual LLM outputs**. The synthetic generator includes additional non-core labels (`education`, `healthcare`, `recreation`); these are test categories, not additional categories in the manuscript's LLM prompt. Schema, coordinate systems and limitations are described in the [data card](data/sample_public/README.md).

Regenerate a new sample:

```bash
python tools/generate_fake_shenzhen_poi_sample.py --n 100000 --seed 20250710 --out-dir outputs/regenerated
```

This writes uncompressed CSVs. The public road export preserves geometry but not the exact original source ordering/attributes, so this command is deterministic within the released environment but is not claimed to recreate the bundled CSV bytes. The bundled fixtures and their checksums are authoritative for this demonstration.

## LLM And Transformer Paths

Install optional dependencies to inspect/run all notebook features:

```bash
python -m pip install -r requirements-optional.txt
```

For actual semantic inference, install [Ollama](https://ollama.com/), pull `llama3.1:8b`, start its local service, and run the scoring cells in `shenzhen_POI_llm_analysis.ipynb` after the cleaner. The default test covers 20 POIs; the full-scoring section is opt-in and can be expensive. The offline runner deliberately does not call a model or represent fixtures as inference results.

```bash
ollama pull llama3.1:8b
python scripts/run_demo.py --transformer
# Faster Transformer execution check, not paper training:
python scripts/run_demo.py --transformer --epochs 1 --max-train-centers 2000 --max-cores 2
```

The default CPU demo skips Transformer training and changes the mixed-core effective-function quantile from `0.95` to `0.35`, then processes at most four top-ranked cores. It does not apply district quotas or choose cores from known target districts. These changes are for synthetic execution coverage only and are recorded in `run_report.json`.

To retain the source graph selection threshold and remove the demo core cap:

```bash
python scripts/run_demo.py --paper-parameters --transformer
```

This still uses fake POIs and pseudo semantics, so it **does not reproduce paper results**. The image itself now retains the original 10 m pixel grid and values without resampling. Runtime and core counts depend on the data and hardware. Full-precision training may differ across CPU/GPU platforms.

## Privacy And Reproducibility

- Only allowlisted source files and synthetic/public assets are distributed.
- No real POI CSV, LLM cache, executed Notebook, private experiment result, model checkpoint, manuscript draft, or credential is included.
- [Provenance](docs/provenance.json) records source Notebook hashes and asset transformations without private POI values.
- [Checksums](docs/SHA256SUMS.txt) identify the released payload.
- Tests check synthetic IDs/schema, deterministic generation, clean Notebook state, and public GIS assets. The runner additionally checks valid AOIs, raster alignment and zero overlap with invalid image pixels.
- GitHub Actions runs the non-Transformer synthetic workflow. A local verification record is supplied in [docs/verification.json](docs/verification.json).

## Sources And Licenses

Code is released under the [MIT License](LICENSE). Bundled road-informed synthetic spatial databases and OSM roads are distributed under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/); preserve the OpenStreetMap attribution and applicable database obligations. Image terms are separate. See [third-party notices](THIRD_PARTY_NOTICES.md).

Roads: Copyright OpenStreetMap contributors. [OpenStreetMap copyright and license](https://www.openstreetmap.org/copyright).

Image: Contains modified Copernicus Sentinel data 2025. The supplied raster has band descriptions but no retained scene/product identifiers or acquisition metadata. Its filename year is not evidence of a specific acquisition date. This release preserves the original supplied TIFF exactly, but does not establish an exact remote-sensing acquisition recipe. [Copernicus Sentinel data terms](https://dataspace.copernicus.eu/terms-and-conditions).

## Citation And Availability

Repository: https://github.com/shuyuanxing7ian-afk/shenzhen-poi-cbd

When citing this implementation, include the repository URL, release tag `v1.0.1`, and the exact commit used. Version `v1.0.1` restores the native 10 m image; the superseded `v1.0.0` tag used a downsampled image. The accompanying manuscript is titled **Continuous CBD boundary delineation through LLM-assisted semantic and spatial fusion**. Author names, publication venue and DOI are intentionally not invented; add the accepted bibliographic record when available.

Suggested data-availability wording:

> Source code and a fully synthetic Shenzhen POI demonstration dataset are available at https://github.com/shuyuanxing7ian-afk/shenzhen-poi-cbd. The original POI records used in the experiments are not publicly released because of data-security and redistribution restrictions. The synthetic sample supports workflow execution checks and does not reproduce the reported empirical results.
