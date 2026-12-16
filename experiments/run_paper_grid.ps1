<#
Paper reproduction grid: single-frame YOLOv8s on the image dataset (PyroNear2025-I), following the
paper's protocol: grid search over epochs {50,100} x batch size {32,64}, configuration chosen on
VALIDATION F1, test reported at the val-tuned threshold (IoU > 0.1 matching).

Usage (from a PowerShell prompt, close Chrome/Edge/other GPU-heavy apps first):
  .\experiments\run_paper_grid.ps1                 # epochs 50,100 x batch 32  (~2.5 h)
  .\experiments\run_paper_grid.ps1 -DryRun         # show the plan, run nothing
  .\experiments\run_paper_grid.ps1 -Batches 32,64 -Force   # adds batch 64 (~29 h, see below)

Notes
 * Batch 32 runs exactly as in the paper (measured: 6.3 GiB peak, 76 img/s on the RTX 5050).
 * Batch 64 does NOT fit in 8 GB (12.5 GiB peak): it spills into system RAM at ~5 img/s (~11 min per
   epoch, ~29 h for both runs). Ultralytics also accumulates gradients to a nominal batch of 64 (nbs=64), so batch 32 and
   64 give the same weight update; they differ only in BatchNorm statistics (32 vs 64 images).
 * Image size: the paper does not state it; the repo default (640) is used.
 * Runs that already have a summary.txt are skipped, so the script can simply be started again after
   an interruption (an unfinished run restarts from scratch).
 * While it runs, Windows is kept awake (the sleep timer is 15 min); the setting is released at the end.
#>
param(
    [string]$Epochs = '50,100',
    [string]$Batches = '32',
    [int]$ImgSize = 640,
    [string]$Prefix = 'y8s_640',
    [switch]$DryRun,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$exp = $PSScriptRoot
$proj = (Resolve-Path "$exp\..").Path
$py = "$proj\.venv\Scripts\python.exe"
$model = "$proj\pretrained_models\ultralytics\yolov8s.pt"
$epochList = @($Epochs -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })
$batchList = @($Batches -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })

function Get-SecPerEpoch([int]$b) { if ($b -le 16) { 50 } elseif ($b -le 32) { 62 } else { 690 } }   # measured
function Get-NeedGiB([int]$b) { [math]::Round(0.194 * $b + 0.9, 1) }                                    # fitted on probes

# ---- plan ------------------------------------------------------------------------------------
$plan = foreach ($b in $batchList) { foreach ($e in ($epochList | Sort-Object)) {
        [pscustomobject]@{ Run = "${Prefix}_e${e}_b${b}"; Epochs = $e; Batch = $b; Hours = [math]::Round($e * (Get-SecPerEpoch $b) / 3600 + 0.03, 1) } } }
Write-Host "Plan (imgsz $ImgSize, YOLOv8s from $model):"
$plan | Format-Table -AutoSize | Out-String | Write-Host
Write-Host ("Estimated total: {0:N1} h" -f (($plan | Measure-Object Hours -Sum).Sum))

# ---- preflight --------------------------------------------------------------------------------
$problems = @()
if (-not (Test-Path $py)) { $problems += "venv python not found: $py" }
if (-not (Test-Path $model)) { $problems += "pretrained weights not found: $model" }
if (-not (Test-Path "$proj\Datasets\datasets-pyro\Pyro25\images\train")) { $problems += "dataset not found under Datasets\datasets-pyro\Pyro25" }
$freeMiB = [int](nvidia-smi --query-gpu=memory.free '--format=csv,noheader,nounits' | Select-Object -First 1)
$freeGiB = [math]::Round($freeMiB / 1024, 1)
foreach ($b in $batchList) {
    $need = Get-NeedGiB $b
    if ($b -gt 32) { $problems += "batch $b needs ~$need GiB but the card has 8: it will spill into system RAM (~5 img/s). Add -Force to run it anyway." }
    elseif ($freeGiB -lt $need) { $problems += "batch $b needs ~$need GiB of free VRAM, only $freeGiB GiB is free: close Chrome/Edge/VS Code/Claude and other GPU apps (or use a smaller -Batches)." }
}
Write-Host "Free VRAM: $freeGiB GiB"
if ($problems) {
    $problems | ForEach-Object { Write-Warning $_ }
    if ($DryRun) { Write-Host "(dry run: would stop here without -Force)" }
    elseif (-not $Force) { throw "Preflight failed (use -Force to override)." }
}
if ($DryRun) { return }

# ---- run --------------------------------------------------------------------------------------
if (-not ('Native.Power' -as [type])) {
    Add-Type -Namespace Native -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
}
[void][Native.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep
$transcribing = $false
try { Start-Transcript -Path "$exp\${Prefix}_grid_$(Get-Date -Format 'yyyyMMdd_HHmm').log" | Out-Null; $transcribing = $true }
catch { Write-Warning "Transcript not available in this host ($_); per-run logs are still written in each run folder." }
$failed = @()
$t0 = Get-Date
try {
    foreach ($row in $plan) {
        if (Test-Path "$exp\$($row.Run)\summary.txt") { Write-Host "== skip $($row.Run): already finished"; continue }
        Write-Host "`n######## $($row.Run)  (epochs $($row.Epochs), batch $($row.Batch))  started $(Get-Date -Format 'HH:mm:ss') ########"
        try {
            & "$exp\run_image_experiment.ps1" -Name $row.Run -Model $model -ImgSize $ImgSize -Batch $row.Batch -Epochs $row.Epochs
        }
        catch {
            Write-Warning "$($row.Run) FAILED: $_"
            $failed += $row.Run
        }
    }
    Write-Host "`n######## summary ########"
    & $py "$exp\summarize_grid.py" $exp $Prefix
}
finally {
    [void][Native.Power]::SetThreadExecutionState([uint32]2147483648)   # ES_CONTINUOUS only: release
    Write-Host ("`nTotal wall time: {0:N1} h. Failed runs: {1}" -f (((Get-Date) - $t0).TotalHours), $(if ($failed) { $failed -join ', ' } else { 'none' }))
    if ($transcribing) { Stop-Transcript | Out-Null }
}
