# IN-1K V9 multi-seed 正式 eval（s43/s44）— 见 docs/in1k_eval.md
powershell -NoProfile -File (Join-Path $PSScriptRoot "run_in1k_eval.ps1") -Target multiseed @args
