# From smoke to coordinates

Code, derived data and trained models for the manuscript

> Hussain, H. M., Khan, J. A. *From smoke to coordinates: a spatially explicit evaluation of camera-based wildfire detection.* Prepared for *Computers, Environment and Urban Systems*, special issue "GeoAI and spatial data science for fire research".

The study trains a single-frame smoke detector on the PyroNear2025 benchmark (Lostanlen et al., 2025) and evaluates it as a spatial system on the HPWREN camera network of southern California:

1. **Detection.** Performance on the official split compared with date-blocked and tower-blocked cross-validation, and a temporal CNN-LSTM filter on video.
2. **Geolocation.** Detector boxes are turned into bearings from each camera's position and azimuth, triangulated into fire locations, corrected by per-camera azimuth calibration and validated against reported incident origins (WFIGS).
3. **Satellites.** Camera-detected fires are compared with NASA FIRMS hotspots (MODIS, VIIRS): which system sees the fire first, and how close each places it to the reported origin.
4. **Network design.** Terrain viewsheds of the camera networks in San Diego County, tower siting by greedy and exact maximal covering, and siting weighted by modelled ignition likelihood and housing exposure.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | training and evaluation runners (`run_paper_grid.ps1`, `run_image_experiment.ps1`, `run_date_cv.ps1`), fold builders and scorers, the camera-novelty analysis and the scripts that make the paper's tables and figures |
| `experiments/y8s_640_e50_b32/`, `experiments/y8s_640_e100_b32/` | the two benchmark runs: validation-tuned threshold (`best_conf.csv`), test scores overall and per camera network (`results_test*.csv`, `summary.txt`), training curves (`train/*/results.csv`) |
| `experiments/grid_y8s_640.md` | run selection on validation F1 |
| `experiments/date_cv/`, `experiments/location_cv/` | blocked cross-validation on HPWREN: fold assignment (`folds.csv`), per-image outcomes (`cv_per_image.csv`), summary (`cv_summary.md`), training curves (`fold*/train/*/results.csv`) |
| `experiments/site_transfer/` | detection by camera novelty (Table S2) |
| `experiments/geo/` | GeoAI chain: camera inventory and coordinates (`sites.csv`, `image_index.csv`, `camera_aliases.csv`, `manual_sites.csv`), bearings (`obs_*`), triangulated fires (`tri_*`), incident matches (`val_*`), azimuth calibration (`cal_*`), detector-versus-label comparisons (`compare_*`), satellite comparison (`firms_gt_units.csv`); `coverage/` and `coverage_risk/` hold the viewshed, siting and risk results |
| `experiments/video/` | video model: clip index (`sequences.csv`), LSTM training log and scores (`lstm_e50/`), results (`results_e50/`) |
| `paper/tables/` | every table of the paper and its supplement (Markdown and CSV) |
| `models/` | model card and checksums; the weights are on the Releases page |
| `patches/` | our fixes to the benchmark's code |

Tags in `experiments/geo/` file names: `gt` labelled boxes (all splits); `gt_vt` labelled boxes of the val and test splits; `pred_y8s_640_e50_b32` the selected detector on val and test; `oof` and `oof06` date-blocked out-of-fold detector boxes at the fold thresholds and at 0.06; `loc` tower-blocked out-of-fold boxes; `rect` and `equi` the rectilinear and equidistant lens models.

## Setup

Tested on Windows 11 with Python 3.13 and an NVIDIA RTX 5050 (8 GB); training a detector at batch 32 needs about 7 GB of GPU memory. Commands below are PowerShell, run from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # `python` below is the environment's
python -m pip install -r requirements.txt

# the benchmark's code (Lostanlen et al., 2025) with our fixes
git clone https://github.com/joseg20/wildfires2025.git
cd wildfires2025
git checkout 6ee177b
git apply ..\patches\wildfires2025-local-fixes.patch
cd ..

# dataset configuration: copy, then set `path` to your copy of Pyro25
Copy-Item experiments\configs\pyro25.example.yaml experiments\configs\pyro25.yaml
```

The benchmark's repository has no licence file, so only our changes are distributed here, as a patch. They make the scripts run with YOLOv8s and without a Weights & Biases login, sweep the confidence threshold over 0.01–0.20 as in the benchmark paper (the original tested 0.01 only), handle Windows paths, and free GPU memory before validation (Supplementary Note 2 of the paper).

## Data (not included)

| Data | Source | Folder |
|---|---|---|
| PyroNear2025 images (Pyro25 subset) | Lostanlen et al. (2025), [Google Drive](https://drive.google.com/drive/folders/1-6NR3M9qBi7FTpEt0rhRQeEWD_33mBGH) | `Datasets/datasets-pyro/Pyro25/` |
| PyroNear2025 videos (`pyronear2025-001.zip`) | same | `Datasets/pyronear2025/` |
| HPWREN camera metadata | https://www.hpwren.ucsd.edu/cameras/sites.js and `calibration.js` | `Datasets/geo_sources/hpwren/` (saved as `sites.js.txt`, `calibration.js.txt`) |
| Cal OES camera locations | ArcGIS layer `CalOES_California_Webcams` | `Datasets/geo_sources/caloes_webcams/camera_locations.geojson` |
| AlertWest Oregon cameras | ArcGIS layer `AlertWest_Oregon` | `Datasets/geo_sources/alertwest_oregon/cameras.geojson` |
| WFIGS incident locations (NIFC), 2016–2021 | ArcGIS layer `WFIGS_Incident_Locations` | `Datasets/geo_sources/wfigs/incidents_socal_2016_2021.geojson` |
| NASA FIRMS archive (MODIS_SP, VIIRS_SNPP_SP, VIIRS_NOAA20_SP) | FIRMS area API; needs a free MAP_KEY | `Datasets/geo_sources/firms/hpwren_fires/` |
| Terrain (AWS Terrain Tiles, terrarium encoding) | downloaded on demand by `experiments/geo/terrain.py` | `Datasets/geo_sources/terrain_tiles/<zoom>/` |
| US states and counties (Census cartographic boundaries 2023, KML) | `cb_2023_us_state_20m.zip`, `cb_2023_us_county_500k.zip` | `Datasets/geo_sources/census_states/extracted/`, `Datasets/geo_sources/census_counties/extracted/` |
| 2020 Census tabulation blocks, California | `tl_2020_06_tabblock20.zip` (only the `.dbf` is used) | `Datasets/geo_sources/census_blocks/extracted/` |

The ArcGIS layers are fetched with `experiments/geo/fetch_arcgis_layer.py`; for example the incidents (the `=` after `--bbox` is needed because the value starts with a minus sign):

```powershell
.venv\Scripts\python -I experiments\geo\fetch_arcgis_layer.py `
  https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Incident_Locations/FeatureServer/0 `
  Datasets\geo_sources\wfigs\incidents_socal_2016_2021.geojson `
  --where "FireDiscoveryDateTime >= DATE '2016-01-01' AND FireDiscoveryDateTime < DATE '2022-01-01'" `
  --bbox=-120.5,32.3,-115.5,35.0
```

The camera layers are https://services.arcgis.com/BLN4oKB0N1YSgvY8/arcgis/rest/services/CalOES_California_Webcams/FeatureServer/0 and https://services.arcgis.com/uUvqNMGPm7axC2dD/arcgis/rest/services/AlertWest_Oregon/FeatureServer/0.

## Reproducing the results

Python scripts run with `-I` (isolated mode) and print their arguments with `--help`. The results stored here (geolocation, satellite, coverage and risk outputs, cross-validation summaries) let the table and figure scripts run without repeating the GPU work.

### What is not stored

Per-image predictions (about 15,800 small label files) and the per-frame video tables are left out to keep the repository small. They can be regenerated from the models of release v1.0.0 without retraining:

- **Benchmark run:** save `detector_y8s_640_e50_b32.pt` as `<folder>\y8s_640_e50_b32\weights\best.pt`, then run `.\experiments\run_image_experiment.ps1 -Name y8s_640_e50_b32 -SkipTrain -TrainDir <folder>`.
- **Cross-validation:** build the fold lists with `make_date_folds.py` or `make_location_folds.py` (step 3). Then, for each fold *k*, run `python -I experiments\predict_list.py --weights detector_date_cv_fold<k>.pt --source experiments\date_cv\fold<k>\heldout.txt --out experiments\date_cv\fold<k>\preds --name heldout`, and the same with `val.txt` and `--name val`. Use `detector_location_cv_fold<k>.pt` and `location_cv` for the tower-blocked design. Finally run the scorer, which writes the out-of-fold boxes (`oof\`, `oof_tau\`) used in step 4.
- **Video:** `video_index.py` and `detect_frames.py` (step 7).

**1. Benchmark detector (GPU, about 2.2 h on an RTX 5050).** Trains YOLOv8s at batch 32 for 50 and 100 epochs, tunes τ on validation, scores the test split overall and per network, and selects the run on validation F1.

```powershell
.\experiments\run_paper_grid.ps1            # -DryRun shows the plan; -Force skips the free-memory check
```

**2. Camera inventory.**

```powershell
python -I experiments\geo\build_camera_inventory.py --images Datasets\datasets-pyro\Pyro25 --video_zip <path>\pyronear2025-001.zip --geo_sources Datasets\geo_sources --out experiments\geo
```

**3. Blocked cross-validation (GPU, about 40–45 min per fold).**

```powershell
python -I experiments\make_date_folds.py --geo_dir experiments\geo --pyro Datasets\datasets-pyro\Pyro25 --out experiments\date_cv
.\experiments\run_date_cv.ps1
python -I experiments\score_date_cv.py --cv experiments\date_cv --pyro Datasets\datasets-pyro\Pyro25 --main_run experiments\y8s_640_e50_b32

python -I experiments\make_location_folds.py --geo_dir experiments\geo --pyro Datasets\datasets-pyro\Pyro25 --out experiments\location_cv
.\experiments\run_date_cv.ps1 -CvName location_cv
python -I experiments\score_location_cv.py --cv experiments\location_cv --date_cv experiments\date_cv --pyro Datasets\datasets-pyro\Pyro25 --main_run experiments\y8s_640_e50_b32

python -I experiments\site_transfer.py --root .
```

**4. Geolocation.** One chain per set of boxes (bearings, triangulation, incident matching, leave-one-fire-out calibration):

```powershell
.\experiments\geo\run_geo_pipeline.ps1 -Tag gt
.\experiments\geo\run_geo_pipeline.ps1 -Tag gt_vt -Splits val,test
.\experiments\geo\run_geo_pipeline.ps1 -Tag pred_y8s_640_e50_b32 -Run y8s_640_e50_b32 -Splits val,test
.\experiments\geo\run_geo_pipeline.ps1 -Tag oof -Boxes experiments\date_cv\oof_tau\labels -Conf 0
.\experiments\geo\run_geo_pipeline.ps1 -Tag oof06 -Boxes experiments\date_cv\oof\labels -Conf 0.06
.\experiments\geo\run_geo_pipeline.ps1 -Tag loc -Boxes experiments\location_cv\oof_tau\labels -Conf 0
python -I experiments\geo\compare_fires.py --geo_dir experiments\geo --gt gt --pred oof   # likewise oof06, loc
```

**5. Satellites.** Set `$env:FIRMS_MAP_KEY` first; the key is read from the environment and never written to disk.

```powershell
python -I experiments\geo\fetch_firms.py --geo_dir experiments\geo --tag gt --out Datasets\geo_sources\firms\hpwren_fires
python -I experiments\geo\firms_compare.py --geo_dir experiments\geo --firms Datasets\geo_sources\firms\hpwren_fires --tab_out paper\tables
```

**6. Coverage, siting and risk** (run from `experiments\geo`; about 10 min on a CPU).

```powershell
cd experiments\geo
python -I coverage.py --geo_dir . --sources ..\..\Datasets\geo_sources --out_dir coverage --tab_out ..\..\paper\tables
python -I coverage_risk.py --geo_dir . --sources ..\..\Datasets\geo_sources --cov_dir coverage --out_dir coverage_risk --tab_out ..\..\paper\tables
cd ..\..
```

**7. Video model (GPU, about 45 min).**

```powershell
python -I experiments\video\extract_video_zip.py --zip <path>\pyronear2025-001.zip --out Datasets\pyronear2025
python -I experiments\video\video_index.py --data Datasets\pyronear2025\data --image_index experiments\geo\image_index.csv --fire_truth wildfires2025\src\videos\eval\data\fire_truth.json --out experiments\video
python -I experiments\video\detect_frames.py --frames experiments\video\frames.csv --data Datasets\pyronear2025\data --weights <selected detector> --out experiments\video\dets_e50.csv
python -I experiments\video\build_features.py --frames experiments\video\frames.csv --dets experiments\video\dets_e50.csv --data Datasets\pyronear2025\data --out experiments\video\features
python -I experiments\video\train_lstm.py --feat experiments\video\features --out experiments\video\lstm_e50
python -I experiments\video\eval_video.py --frames experiments\video\frames.csv --dets experiments\video\dets_e50.csv --feat experiments\video\features --lstm experiments\video\lstm_e50\lstm.pt --out experiments\video\results_e50
```

### Tables and figures

| Output | Script (arguments) | Files in `paper/tables` or `paper/figures` |
|---|---|---|
| Tables 1a, 1b, 2, 4 | `experiments/make_paper_tables.py --root . --out paper\tables` | `tab_data`, `tab_geodata`, `tab_detection`, `tab_cv` |
| Table 3, Fig. 5 | `experiments/video/make_video_outputs.py --res experiments\video\results_e50 --fig_out paper\figures --tab_out paper\tables` | `tab_video`, `fig_video` |
| Table 5, Table S4, Fig. 8 | `experiments/geo/make_detector_geoloc.py --geo_dir experiments\geo --sources Datasets\geo_sources --cv_dir experiments\date_cv --loc_cv_dir experiments\location_cv --fig_out paper\figures --tab_out paper\tables` | `tab_detector_geoloc`, `tab_detector_geoloc_paired`, `fig_detector_geoloc` |
| Table 6, Fig. 9 | `experiments/geo/firms_compare.py` (step 5); `experiments/geo/make_firms_fig.py --geo_dir experiments\geo --fig_out paper\figures` | `tab_firms`, `fig_firms` |
| Table 7, Fig. 10 | `experiments/geo/coverage.py` (step 6); `experiments/geo/make_coverage_fig.py --cov_dir coverage --sources ..\..\Datasets\geo_sources --fig_out ..\..\paper\figures` (from `experiments\geo`) | `tab_coverage`, `fig_coverage` |
| Table 8, Table S6, Fig. 11 | `experiments/geo/coverage_risk.py` (step 6); `experiments/geo/make_risk_fig.py --risk_dir coverage_risk --cov_dir coverage --sources ..\..\Datasets\geo_sources --fig_out ..\..\paper\figures` (from `experiments\geo`) | `tab_risk`, `tab_ignition_model`, `fig_risk` |
| Tables S1, S5 | `experiments/make_supp_tables.py --root . --out paper\tables` | `tab_cv_folds`, `tab_coverage_sensitivity` |
| Table S2 | `experiments/site_transfer.py --root .` (step 3) | `tab_site_transfer` |
| Table S3 | `experiments/geo/make_offsets_table.py --geo_dir experiments\geo --tab_out paper\tables` | `tab_offsets` |
| Fig. 1 | `experiments/make_pipeline_fig.py --root . --out paper\figures` | `fig_pipeline` |
| Figs. 2, 6, 7 | `experiments/geo/make_maps.py --geo_dir experiments\geo --sources Datasets\geo_sources --out paper\figures` | `fig_study_area`, `fig_split_overlap`, `fig_triangulation` |
| Fig. 3 | `experiments/make_examples_fig.py --pyro Datasets\datasets-pyro\Pyro25 --out paper\figures` | `fig_examples` |
| Fig. 4 | `experiments/make_flowchart_fig.py --root . --out paper\figures` (reads the manuscript's caption file, not included) | `fig_flowchart` |
| Graphical abstract | `experiments/make_graphical_abstract.py --root . --out paper\figures` | `graphical_abstract` |

## Trained models

The 12 detectors and the video LSTM (267 MB) are attached to release v1.0.0; see [`models/README.md`](models/README.md) for what each file is and how to load it.

## Licence

The code and the model weights are released under the GNU Affero General Public License v3.0 ([`LICENSE`](LICENSE)); the detectors are fine-tuned from Ultralytics YOLOv8s, which is distributed under the same licence. Third-party data keep their providers' terms, and no images from the benchmark are included here.

## Notes

The analysis code was written with the assistance of Claude (Anthropic), used through Claude Code, as stated in the manuscript.

## References

Lostanlen, M., Isla, N., Guillen, J., Zanca, R., Veith, F., Buc, C., Barriere, V., 2025. Constructing a real-world benchmark for early wildfire detection with the new PYRONEAR-2025 dataset. arXiv:2402.05349.
