<#
Runs one single-frame (image) experiment end to end with the (fixed) wildfires2025 scripts,
following the paper's protocol:
  1. train     : wildfires2025\src\images\train\train.py
  2. predict   : run_predicctions.py on val and test (conf 0.01, NMS IoU 0.01)
  3. tune      : compute_scores.py on VAL -> best threshold (grid 0.01..0.20) -> best_conf.csv
  4. test      : compute_scores_test.py on TEST with that threshold (paper metric, IoU > 0.1)
  5. by source : the same on TEST for each camera network (file-name prefix)
Everything goes to experiments\<Name>\ (train run in experiments\<Name>\train\<Name>\).

Example:
  .\run_image_experiment.ps1 -Name yolov8s_640 -ImgSize 640 -Batch 16 -Epochs 100
  .\run_image_experiment.ps1 -Name yolov8s_640 -SkipTrain        # re-evaluate an existing run
  .\run_image_experiment.ps1 -Name x -SkipTrain -TrainDir <folder holding <run>\weights\best.pt>
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    # absolute path to the cached COCO weights (Ultralytics' bare-name download lands in the current folder)
    [string]$Model = "$PSScriptRoot\..\pretrained_models\ultralytics\yolov8s.pt",
    [int]$ImgSize = 640,
    [int]$Batch = 16,
    [int]$Epochs = 100,
    [int]$Patience = 100,
    [int]$Seed = 0,
    [string]$DataConfig = "$PSScriptRoot\configs\pyro25.yaml",
    [string]$DataRoot = "$PSScriptRoot\..\Datasets\datasets-pyro\Pyro25",
    [switch]$SkipTrain,
    [string]$TrainDir = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$proj = (Resolve-Path "$PSScriptRoot\..").Path
$py = "$proj\.venv\Scripts\python.exe"
$src = "$proj\wildfires2025\src\images"
$DataRoot = (Resolve-Path $DataRoot).Path
$out = "$PSScriptRoot\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
Push-Location $out   # run_predicctions.py writes models\... relative to the current folder
try {

function Invoke-Step([string]$label, [string[]]$pyArgs, [string]$log) {
    Write-Host "== $label  ($(Get-Date -Format 'HH:mm:ss'))"
    & $py @pyArgs *> $log
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE), see $log" }
}

if (-not $SkipTrain) {
    Invoke-Step 'train' @("$src\train\train.py", '--model_weights', $Model, '--data_config', $DataConfig,
        '--epochs', "$Epochs", '--img_size', "$ImgSize", '--batch_size', "$Batch", '--patience', "$Patience",
        '--seed', "$Seed", '--project', "$out\train", '--name', $Name, '--exist_ok') "$out\train.log"
}
if (-not $TrainDir) { $TrainDir = "$out\train" }
$weights = @(Get-ChildItem $TrainDir -Recurse -Filter best.pt -ErrorAction SilentlyContinue)
if ($weights.Count -eq 0) { throw "No best.pt under $TrainDir" }
Write-Host "== weights: $($weights.FullName -join ', ')"

foreach ($split in 'val', 'test') {
    Invoke-Step "predict $split" @("$src\eval\run_predicctions.py", '--data_directory', "$DataRoot\images\$split",
        '--model_directory', $TrainDir, '--project', $split, '--overwrite') "$out\predict_$split.log"
}

Invoke-Step 'tune threshold on val' @("$src\eval\compute_scores.py", '--gt_folder', "$DataRoot\labels\val",
    '--pred_folder', "$out\models\val\test_preds", '--save_conf_csv', "$out\best_conf.csv") "$out\scores_val.log"

Invoke-Step 'score test' @("$src\eval\compute_scores_test.py", '--gt_folder', "$DataRoot\labels\test",
    '--pred_folder', "$out\models\test\test_preds", '--conf_file', "$out\best_conf.csv",
    '--out_csv', "$out\results_test.csv") "$out\scores_test.log"

foreach ($cat in 'hpwren', 'awf', 'pyronear', 'chile', 'adf') {
    Invoke-Step "score test:$cat" @("$src\eval\compute_scores_test.py", '--gt_folder', "$DataRoot\labels\test",
        '--pred_folder', "$out\models\test\test_preds", '--conf_file', "$out\best_conf.csv", '--cat', $cat,
        '--out_csv', "$out\results_test_$cat.csv") "$out\scores_test_$cat.log"
}

Write-Host "== summary (paper metric: P/R/F1 at the val-tuned threshold, IoU > 0.1)"
Get-Content "$out\best_conf.csv"
$rows = @(Import-Csv "$out\results_test.csv" | ForEach-Object { $_ | Add-Member -PassThru NoteProperty Group 'test (all)' })
foreach ($cat in 'hpwren', 'awf', 'pyronear', 'chile', 'adf') {
    $rows += Import-Csv "$out\results_test_$cat.csv" | ForEach-Object { $_ | Add-Member -PassThru NoteProperty Group "test:$cat" }
}
$table = $rows | Select-Object Group, 'Confidence Threshold',
    @{n = 'Precision'; e = { [math]::Round([double]$_.Precision, 3) } },
    @{n = 'Recall'; e = { [math]::Round([double]$_.Recall, 3) } },
    @{n = 'F1'; e = { [math]::Round([double]$_.'F1 Score', 3) } }, TP, FP, FN |
    Format-Table -AutoSize | Out-String -Width 200
Set-Content -Path "$out\summary.txt" -Value $table -Encoding utf8
Write-Host $table
}
finally { Pop-Location }
