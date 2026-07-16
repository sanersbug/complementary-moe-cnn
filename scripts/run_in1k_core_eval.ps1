# IN-1K NC-P0 五条正式 eval（s42）— 见 docs/in1k_eval.md
powershell -NoProfile -File (Join-Path $PSScriptRoot "run_in1k_eval.ps1") -Target core @args
