**Table 1b. Geodata used for geolocation and validation**

| Dataset | Provider | Content used | Role |
|---|---|---|---|
| HPWREN camera metadata (sites.js) | HPWREN, UC San Diego | 82 sites: position, elevation, declared azimuth, 90° view | camera bearings (Section 4.3); networks N1 and N2 (Section 4.8) |
| Cal OES public camera layer | California Governor's Office of Emergency Services | 1,430 ALERTCalifornia / ALERTWildfire cameras (traffic cameras excluded) | ALERTWildfire camera positions; network N3 (Section 4.8) |
| AlertWest Oregon camera layer | AlertWest | 73 cameras | ALERTWildfire camera positions |
| WFIGS incident locations | National Interagency Fire Center (IRWIN) | 20,256 incidents, 2016-2021, study box | reference origins and discovery times (Sections 4.4-4.5); ignitions for coverage and siting (Sections 4.8-4.9) |
| FIRMS active fires (archive) | NASA LANCE / FIRMS | 6,303 hotspots: MODIS, VIIRS S-NPP, VIIRS NOAA-20 | satellite comparison (Section 4.7) |
| 2020 Census tabulation blocks (TIGER/Line) | US Census Bureau | 28,633 blocks in San Diego County: 1,228,505 housing units, interior points | housing exposure and covariates (Section 4.9) |
| Terrain tiles | AWS Open Data (Mapzen terrarium) | elevation at zoom 11 (about 64 m) and coarser | line of sight (Section 4.8); terrain covariates (Section 4.9); basemaps |
| Cartographic boundaries (2023) | US Census Bureau | state and county boundaries | study area and maps |
