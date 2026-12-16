<#
Step 5e: run the whole GeoAI chain for one set of boxes (ground truth or a detector's predictions):
  bearings.py -> triangulate.py -> match_incidents.py -> calibrate.py (leave-one-fire-out)
Outputs in experiments\geo\: obs_<Tag>.csv, tri_<Tag>_rect_{pairs,fires}.csv, val_<Tag>_rect_{matches,rays}.csv,
cal_<Tag>_rect_{lofo,offsets}.csv, pipeline_<Tag>.log

Examples (from the project root):
  .\experiments\geo\run_geo_pipeline.ps1 -Tag gt_vt -Splits val,test
  .\experiments\geo\run_geo_pipeline.ps1 -Tag pred_y8s_640_e50_b32 -Run y8s_640_e50_b32 -Splits val,test
  (-Run reads the val-tuned threshold from experiments\<Run>\best_conf.csv unless -Conf is given)
#>
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$Run = "",            # experiment folder name; empty = ground-truth boxes (unless -Boxes)
    [string]$Boxes = "",          # any prediction label folder (may contain {split}), e.g. experiments\date_cv\oof\labels
    [double]$Conf = -1,           # min box confidence; -1 = the run's val-tuned threshold
    [string[]]$Splits = @("train", "val", "test")
)
$ErrorActionPreference = "Stop"
$Splits = ($Splits -join ",")
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$py = Join-Path $root ".venv\Scripts\python.exe"
$geo = Join-Path $root "experiments\geo"
$pyro = Join-Path $root "Datasets\datasets-pyro\Pyro25"
$inc = Join-Path $root "Datasets\geo_sources\wfigs\incidents_socal_2016_2021.geojson"

if ($Boxes -ne "") {
    $boxes = (Resolve-Path $Boxes).Path
    if ($Conf -lt 0) { throw "-Boxes needs -Conf" }
} elseif ($Run -eq "") {
    $boxes = "gt"; $Conf = 0
} else {
    $boxes = Join-Path $root "experiments\$Run\models\{split}\test_preds\$Run\labels"
    if ($Conf -lt 0) {
        $Conf = [double](Import-Csv (Join-Path $root "experiments\$Run\best_conf.csv") | Select-Object -First 1).conf
    }
}
$log = Join-Path $geo "pipeline_$Tag.log"
"== $Tag  boxes=$boxes  conf=$Conf  splits=$Splits  ($(Get-Date -Format s))" | Tee-Object -FilePath $log

function Invoke-Step([string]$name, [string[]]$argv) {
    "-- $name" | Tee-Object -FilePath $log -Append
    & $py -I (Join-Path $geo $name) @argv 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

Invoke-Step "bearings.py" @("--geo_dir", $geo, "--images", $pyro, "--boxes", $boxes, "--conf", "$Conf",
                            "--splits", $Splits, "--out", (Join-Path $geo "obs_$Tag.csv"))
Invoke-Step "triangulate.py" @("--obs", (Join-Path $geo "obs_$Tag.csv"), "--model", "rectilinear",
                               "--out_prefix", (Join-Path $geo "tri_${Tag}_rect"))
Invoke-Step "match_incidents.py" @("--fires", (Join-Path $geo "tri_${Tag}_rect_fires.csv"), "--obs", (Join-Path $geo "obs_$Tag.csv"),
                                   "--incidents", $inc, "--before_h", "3", "--after_h", "1",
                                   "--out_prefix", (Join-Path $geo "val_${Tag}_rect"))
Invoke-Step "calibrate.py" @("--obs", (Join-Path $geo "obs_$Tag.csv"), "--fires", (Join-Path $geo "tri_${Tag}_rect_fires.csv"),
                             "--matches", (Join-Path $geo "val_${Tag}_rect_matches.csv"),
                             "--out_prefix", (Join-Path $geo "cal_${Tag}_rect"))
"== done $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
