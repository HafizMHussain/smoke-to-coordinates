# From smoke to coordinates

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25514748.svg)](https://doi.org/10.5281/zenodo.25514748)

Code, results and trained models for the paper *From smoke to coordinates: a spatially explicit evaluation of camera-based wildfire detection* (Hussain & Khan, manuscript for *Computers, Environment and Urban Systems*).

We train a YOLOv8s smoke detector on the PyroNear2025 benchmark, turn its detections on HPWREN cameras into fire locations by triangulation, compare them with NASA FIRMS satellite hotspots, and study camera coverage and siting in San Diego County.

## Contents

| Folder | Contents |
|---|---|
| `experiments/` | training, evaluation and analysis scripts, with summary results |
| `experiments/geo/` | geolocation, satellite comparison, coverage and siting |
| `experiments/video/` | temporal (CNN-LSTM) model |
| `paper/tables/` | tables of the paper and its supplement |
| `models/` | model card; the weights are in [release v1.0.0](https://github.com/HafizMHussain/smoke-to-coordinates/releases/tag/v1.0.0) |
| `patches/` | our fixes to the benchmark code |

## Setup

Tested with Python 3.13 on Windows 11 and an 8 GB NVIDIA GPU.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

git clone https://github.com/joseg20/wildfires2025.git
cd wildfires2025
git checkout 6ee177b
git apply ..\patches\wildfires2025-local-fixes.patch
cd ..
```

Copy `experiments/configs/pyro25.example.yaml` to `pyro25.yaml` and set the path to the dataset.

## Data

The data are not included:

- PyroNear2025 images and videos ([Lostanlen et al., 2025](https://drive.google.com/drive/folders/1-6NR3M9qBi7FTpEt0rhRQeEWD_33mBGH))
- HPWREN camera metadata ([hpwren.ucsd.edu](https://www.hpwren.ucsd.edu/cameras/))
- WFIGS incident locations (NIFC) and NASA FIRMS hotspots (set your MAP_KEY in `FIRMS_MAP_KEY`)
- AWS Terrain Tiles and US Census boundaries and 2020 blocks

## Running

| Step | Scripts |
|---|---|
| Detector training and scoring | `experiments/run_paper_grid.ps1` |
| Blocked cross-validation | `experiments/make_date_folds.py`, `make_location_folds.py`, `run_date_cv.ps1`, `score_date_cv.py`, `score_location_cv.py` |
| Geolocation | `experiments/geo/build_camera_inventory.py`, `run_geo_pipeline.ps1` |
| Satellite comparison | `experiments/geo/fetch_firms.py`, `firms_compare.py` |
| Coverage and siting | `experiments/geo/coverage.py`, `coverage_risk.py` |
| Video model | `experiments/video/` |
| Tables and figures | `make_*.py` in `experiments/` and `experiments/geo/` |

Most scripts list their options with `--help`. With the stored results, the table and figure scripts run without retraining (they still need the data above).

## Licence

AGPL-3.0 (see [`LICENSE`](LICENSE)), the same licence as Ultralytics YOLOv8. Third-party data keep their own terms.

The code was written with the assistance of Claude (Anthropic), as stated in the paper.

## Reference

Lostanlen, M., Isla, N., Guillen, J., Zanca, R., Veith, F., Buc, C., & Barriere, V. (2025). Constructing a real-world benchmark for early wildfire detection with the new PYRONEAR-2025 dataset. arXiv:2402.05349.
