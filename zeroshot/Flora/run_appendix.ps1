# Flora Appendix experiments not yet run for PRIZM (nesy4_1_1_fuse.py), seed 1, PRIZM only (no No-KG reruns).
#   Table 10: NTU-60 Xview / NTU-120 Xset (STAR)      --feat xview
#   Table 11: PKU-MMD I Xsub / Xview (STAR)            --feat pku   (lane P, only with -Only P)
#   Table 12: STAR-SMIE random splits (Shift-GCN)      --feat starsmie
#   Table 14: low-shot 5% / 50% (SynSE)                --feat synse --low-shot
# Three lanes run side by side; each lane runs its commands one after another (ZSL first, then GZSL).
# Lane logs: output\nesy\appendix_lane*.log
# Usage: powershell -ExecutionPolicy Bypass -File run_appendix.ps1 [-Only B]
param([string[]]$Only)

$Py = 'C:\Users\ADMIN\miniconda3\envs\reason\python.exe'
$Flora = $PSScriptRoot
$Script = Join-Path $Flora 'nesy4_1_1_fuse.py'
$LogDir = Join-Path $Flora 'output\nesy'
$Common = '--seeds 1 --no-baselines --eval-class-chunk 8 --test-batch-size 256'   # PRIZM only, compared with Flora's paper numbers

$Lanes = [ordered]@{
    'A' = @('--feat xview --tasks 55 48 110 96',
            '--feat xview --tasks 55 48 110 96 --setting GZSL')
    'B' = @('--feat starsmie --tasks 55s1 55s2 55s3',
            '--feat starsmie --tasks 55s1 55s2 55s3 --setting GZSL')
    # PKU-MMD I, run later on its own: -Only P
    'P' = @('--feat pku --tasks 46 39 46v 39v',
            '--feat starsmie --tasks 46s1 46s2 46s3',
            '--feat pku --tasks 46 39 46v 39v --setting GZSL',
            '--feat starsmie --tasks 46s1 46s2 46s3 --setting GZSL',
            # SA-DVAE PKU split 3 (max_length 20) had truncated primitive descriptions before embed_primitives
            '--feat sadave --tasks 46s3 --out-root output/nesy/pku_full_primitives',
            '--feat sadave --tasks 46s3 --out-root output/nesy/pku_full_primitives --setting GZSL')
    'C' = @('--feat synse --tasks 55 48 110 96 --low-shot --percentage 0.05',
            '--feat synse --tasks 55 48 110 96 --low-shot --percentage 0.5')
}

New-Item -ItemType Directory -Force $LogDir | Out-Null
foreach ($lane in $Lanes.Keys) {
    if ($Only -and $lane -notin $Only) { continue }
    if (-not $Only -and $lane -eq 'P') { continue }
    $log = Join-Path $LogDir "appendix_lane$lane.log"
    $bat = Join-Path $LogDir "appendix_lane$lane.cmd"
    $lines = @('@echo off') + ($Lanes[$lane] | ForEach-Object {
        "echo ==== %date% %time% $_ >> `"$log`""
        "`"$Py`" -u `"$Script`" $_ $Common >> `"$log`" 2>&1"
    }) + @("echo ==== %date% %time% lane $lane done >> `"$log`"")
    Set-Content -Path $bat -Value $lines -Encoding ASCII
    Start-Process cmd.exe -ArgumentList '/c', "`"$bat`"" -WindowStyle Hidden
    Write-Host "lane $lane -> $log"
}
