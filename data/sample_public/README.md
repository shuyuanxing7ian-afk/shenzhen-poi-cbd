# Synthetic Shenzhen POI Data Card

## Purpose And Provenance

100,000 fully synthetic POIs for software demonstration, using a fixed generation seed (`20250710`), template-based records, manually specified business-area priors, and public OSM roads. The private dataset was used only to identify the input column schema, not to copy records or fit distributions. These samples are neither real POIs nor validated synthetic representations of Shenzhen's spatial economy.

The compressed files are UTF-8 CSVs with a BOM. Read with `pandas.read_csv(path, encoding="utf-8-sig")`; gzip compression is inferred from the filename.

## Cleaned Schema

| Column | Meaning |
| --- | --- |
| `id` | Unique generated `FAKE_SZ25_` identifier |
| `name`, `address` | Template-generated name and address; not verified real premises |
| `adname` | District generation prior in Chinese |
| `business_area` | Optional manually specified business-area prior |
| `plongcj02`, `platgcj02` | Approximate converted GCJ-02 longitude and latitude in degrees |
| `wgslng`, `wgslat` | Synthetic WGS84 longitude and latitude in degrees; use these for GIS |
| `type` | Semicolon-separated category hierarchy |
| `category_l1`, `category_l2`, `category_l3` | Synthetic category labels |
| `rating` | Generated value from 0 to 5; no empirical ratings |
| `photos_url` | Placeholder under `https://example.invalid/`; no photos are supplied |
| `updatetime` | Generated 2025 timestamp; not an observed update time |
| `has_business_area` | 1 if a business-area prior is present, otherwise 0 |

## Additional Semantic Fixture Columns

| Column | Meaning |
| --- | --- |
| `llm_cbd_relevance` | Deterministic pseudo relevance in [0, 5] |
| `llm_function_type` | Generated function type, including additional synthetic non-core categories |
| `llm_is_core_cbd_function` | Generated Boolean flag |
| `llm_reason` | Template explanation, not model reasoning |

The `llm_` prefix matches the method's downstream schema; it does **not** indicate actual inference. No confidential prompts, responses or LLM caches are distributed.

## Limitations

- Area, category and spatial distributions are design assumptions, not estimates of the private data.
- Public-road proximity and manually assigned district/business-area priors do not guarantee valid buildings, land use or administrative containment.
- Duplicate names/addresses can be merged by the original cleaner, changing point coordinates and counts.
- No CBD ground truth, real-world accuracy measure or manuscript-result reproduction is supported.
- Deterministic semantic fixtures cannot validate LLM model quality; synthetic POIs cannot validate empirical CBD accuracy. The separate public image retains its original 10 m resolution.

Road-informed spatial databases in this directory are supplied under ODbL 1.0, with attribution to OpenStreetMap contributors. See the repository third-party notices. Generated names/ratings do not claim to describe any actual business.
