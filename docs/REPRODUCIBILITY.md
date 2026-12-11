# Release Adaptations And Scope

This release is a software-execution artifact, not the private experimental dataset. The four method notebooks and Transformer module originate from the author's workspace. The source notebook SHA-256 values are recorded in `provenance.json`.

## Portable Source Changes

1. All Notebook outputs, execution counts, widget metadata and attachments are removed. Paths are relative to the repository root. Interactive map basemaps use OpenStreetMap rather than a provider requiring an API key.
2. Cleaning accepts the Shenzhen district labels used by the synthetic generator instead of a corrupted city-name constant. Duplicate merging, schema mapping, coordinate checks and rating handling are retained. Network-backed optional cleaning maps are omitted.
3. A damaged Chinese food-alias/fallback list in the LLM parser is restored. The prompt, local model identifier, structured inference and full-data cache logic are preserved. Maps remain optional notebook features and may require a separately obtained public city boundary.
4. The graph input reader accepts one scored CSV and preserves its `adname` district labels. The original core-selection algorithm is retained; the earlier private-workspace fake Notebook's hand-authored district quotas are not imported. Entropy sums explicitly exclude zero probabilities, preserving the value while avoiding `log(0)` warnings.
5. The Transformer execution cell now obeys `USE_TRANSFORMER_BOUNDARY_FOR_STEP6`, with explicit epoch/training-sample options. Transformer model code is otherwise copied without pretrained weights or private checkpoints.
6. Road assets are exported to compressed WGS84 GeoJSON with only geometry and needed public road attributes. Attribute/source ordering may differ from the author's original local GPKG.
7. Starting with `v1.0.1`, the supplied 10 m float64 TIFF is distributed byte-for-byte without resampling, dtype conversion, nodata rewriting, or metadata rewriting. Seven byte fragments and a SHA-256 manifest allow normal Git distribution; `tools/prepare_public_assets.py` verifies and atomically reassembles the TIFF. Original size 9013 x 4532 and band order B2/B3/B4/B8 are retained; RGB visualization uses indices 3/2/1. Version `v1.0.0` used a downsampled image and is superseded. All AOI image reads now use the native pixel grid; PNG figures are display previews, not replacement analysis rasters.
8. AOIs are clipped to valid nonzero RGB footprint before export. Empty intersections fail explicitly. Geometry area/perimeter are recomputed. Raster masks additionally clear invalid image pixels to prevent `all_touched` edge leakage. AOI rank masks use uint16; crop names use input district labels.

## Demo Versus Method Configuration

The default `scripts/run_demo.py` performs cleaning, joins the deterministic pseudo semantic fixture, then executes the graph and AOI code cells. It uses `MIXED_CORE_EFFECTIVE_FUNCTION_Q=0.35` rather than 0.95 and caps selected cores to the top four. No district quotas are used. Transformer training is off unless `--transformer` is set.

`--paper-parameters` keeps the source core threshold and removes the demo cap. `--transformer` enables context training; the unmodified default is 8 epochs and at most 60,000 training centers. The fast test uses 1 epoch and 2,000 training centers. These flags do not restore real POI semantics or the private input dataset. The original 10 m raster is included in `v1.0.1` regardless of these flags.

The runner uses Notebook cell IDs by index and tests source compilation. If notebooks are reorganized, update the runner's cell list and execute integration tests again. Do not silently replace the core logic with a separate simplified algorithm.

## Claims This Release Does Not Support

- Exact manuscript core counts, boundaries, accuracy or comparison tables.
- Byte-identical synthetic regeneration from the original unpublished road export.
- Exact satellite-scene reconstruction: no product identifiers or acquisition dates survive in the supplied raster metadata.
- LLM-result or training-result bitwise reproducibility across model builds, hardware and platforms.

Record a release tag and commit in the submitted manuscript. For immutable long-term archiving, archive the tagged repository with an appropriate research repository; no DOI is claimed by this release.
