<#
Step 5e: date-blocked cross-validation of the selected recipe (YOLOv8s COCO init, 640 px, batch 32, 50 epochs, seed 0,
patience 100 = the val-selected run y8s_640_e50_b32), one model per fold of experiments\date_cv\ (make_date_folds.py).
Per fold: train on fold<k>\data.yaml -> predict the held-out HPWREN images (out-of-fold) and the fold's val images
with the paper's settings (conf 0.01, NMS IoU 0.01). A fold with done.txt is skipped, so the script can be restarted.
Keeps Windows awake while running; checks free VRAM first (batch 32 needs ~6.3 GiB; -Force to override).

  .\experiments\run_date_cv.ps1 [-Folds 0,1,2,3,4] [-Force]
  .\experiments\run_date_cv.ps1 -CvName location_cv     # location-blocked CV (make_location_folds.py), same recipe
#>
param(
    [string]$CvName = 'date_cv',
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [int]$Epochs = 50,
    [int]$Batch = 32,
    [int]$ImgSize = 640,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$exp = $PSScriptRoot
$proj = (Resolve-Path "$exp\..").Path
$py = "$proj\.venv\Scripts\python.exe"
$model = "$proj\pretrained_models\ultralytics\yolov8s.pt"
$train = "$proj\wildfires2025\src\images\train\train.py"
$cv = "$exp\$CvName"
Write-Host "CV folder: $cv"

$problems = @()
foreach ($p in $py, $model, $train, "$exp\predict_list.py") { if (-not (Test-Path $p)) { $problems += "missing: $p" } }
foreach ($k in $Folds) { if (-not (Test-Path "$cv\fold$k\data.yaml")) { $problems += "missing fold $k (run make_date_folds.py / make_location_folds.py)" } }
$freeGiB = [math]::Round([int](nvidia-smi --query-gpu=memory.free '--format=csv,noheader,nounits' | Select-Object -First 1) / 1024, 1)
Write-Host "Free VRAM: $freeGiB GiB"
if ($freeGiB -lt 6.0) { $problems += "only $freeGiB GiB of VRAM free (batch $Batch ran fine with 6.3 GiB free): close browsers / GPU apps" }
if ($problems) {
    $problems | ForEach-Object { Write-Warning $_ }
    if (-not $Force) { throw "Preflight failed (use -Force to override)." }
}

if (-not ('Native.Power' -as [type])) {
    Add-Type -Namespace Native -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
}
[void][Native.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep

function Invoke-Step([string]$label, [string[]]$pyArgs, [string]$log) {
    Write-Host "== $label  ($(Get-Date -Format 'HH:mm:ss'))"
    & $py @pyArgs *> $log
    if ($LASTEXITCODE -ne 0) { throw "$label failed (exit $LASTEXITCODE), see $log" }
}

$t0 = Get-Date
$failed = @()
try {
    foreach ($k in $Folds) {
        $d = "$cv\fold$k"
        if (Test-Path "$d\done.txt") { Write-Host "== skip fold ${k}: already done"; continue }
        Write-Host "`n######## fold $k  started $(Get-Date -Format 'HH:mm:ss') ########"
        try {
            if (-not (Test-Path "$d\train\fold$k\weights\best.pt") -or -not (Test-Path "$d\train\fold$k\weights\last.pt") -or
                    ((Import-Csv "$d\train\fold$k\results.csv" -ErrorAction SilentlyContinue | Measure-Object).Count -lt $Epochs)) {
                Invoke-Step "train fold $k" @($train, '--model_weights', $model, '--data_config', "$d\data.yaml",
                    '--epochs', "$Epochs", '--img_size', "$ImgSize", '--batch_size', "$Batch", '--patience', '100',
                    '--seed', '0', '--project', "$d\train", '--name', "fold$k", '--exist_ok') "$d\train.log"
            }
            $w = "$d\train\fold$k\weights\best.pt"
            foreach ($set in 'heldout', 'val') {
                Invoke-Step "predict fold $k $set" @('-I', "$exp\predict_list.py", '--weights', $w, '--source', "$d\$set.txt",
                    '--out', "$d\preds", '--name', $set, '--overwrite') "$d\predict_$set.log"
            }
            Set-Content "$d\done.txt" "done $(Get-Date -Format s)"
        }
        catch {
            Write-Warning "fold $k FAILED: $_"
            $failed += $k
        }
    }
}
finally {
    [void][Native.Power]::SetThreadExecutionState([uint32]2147483648)   # release
    Write-Host ("`nTotal wall time: {0:N1} h. Failed folds: {1}" -f (((Get-Date) - $t0).TotalHours), $(if ($failed) { $failed -join ', ' } else { 'none' }))
}
