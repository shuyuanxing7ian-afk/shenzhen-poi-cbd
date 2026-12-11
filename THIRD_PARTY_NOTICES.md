# Licenses And Data Attribution

## Source Code

Original project source code and release/test utilities: MIT, see `LICENSE`. Dependency packages retain their respective licenses and are not vendored here.

## OpenStreetMap And Spatial Databases

Copyright OpenStreetMap contributors. OpenStreetMap data is available under the Open Data Commons Open Database License (ODbL) 1.0:

- https://www.openstreetmap.org/copyright
- https://opendatacommons.org/licenses/odbl/1-0/
- https://osmfoundation.org/wiki/Attribution_Guidelines

The bundled road export is a reduced-attribute copy of the author's supplied public OSM road extract. The original extract's exact historical query date is not retained in the release; a `2025` source filename alone is not proof of the OSM snapshot date.

The synthetic POI coordinates are road-informed. The bundled synthetic spatial databases are also made available under ODbL 1.0, rather than claiming they are independent of OSM. Preserve attribution and applicable database-license notices when redistributing them or derived databases. Template POI names, addresses, IDs, ratings and semantic fixtures do not identify real observed businesses.

## Copernicus Sentinel Image

Contains modified Copernicus Sentinel data 2025.

The raster is the original supplied 10 m float64 Shenzhen TIFF, distributed as lossless byte fragments and reassembled with SHA-256 verification. No pixels, numeric values, nodata values, or metadata are rewritten. Band descriptions B2/B3/B4/B8 are retained. Scene identifiers, compositing recipe and exact acquisition dates were not present in supplied metadata and are not invented here.

Access and use of Copernicus Sentinel data is governed separately by the Sentinel data legal notice, not the code's MIT license or the road database license:

- https://dataspace.copernicus.eu/terms-and-conditions
- https://cds.climate.copernicus.eu/licences/ec-sentinel

All included datasets are provided for software demonstration without accuracy or suitability warranties.
