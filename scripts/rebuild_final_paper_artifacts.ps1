param(
    [string]$Config = "configs/datasets.yaml"
)

$ErrorActionPreference = "Stop"

$commands = @(
    @("scripts/build_feature_store.py", "--config", $Config),
    @("scripts/build_baseline_artifacts.py", "--config", $Config),
    @("scripts/build_graph_artifacts.py", "--config", $Config),
    @("scripts/train_stgcn_baseline.py", "--config", $Config),
    @("scripts/train_dcrnn_baseline.py", "--config", $Config),
    @("scripts/build_relaxed_graph_artifacts.py", "--config", $Config, "--min-days", "14", "--min-presence-ratio", "0.5"),
    @("scripts/build_relaxed_benchmark_split.py", "--config", $Config),
    @("scripts/train_stgcn_relaxed_baseline.py", "--config", $Config),
    @("scripts/train_tabular_relaxed_baseline.py", "--config", $Config),
    @("scripts/build_stgcn_relaxed_anomalies.py", "--config", $Config),
    @("scripts/build_stgcn_relaxed_attribution.py", "--config", $Config),
    @("scripts/build_stgcn_relaxed_case_studies.py", "--config", $Config),
    @("scripts/build_unified_baseline_comparison.py", "--config", $Config),
    @("scripts/build_strict_ablation_suite.py", "--config", $Config),
    @("scripts/build_final_paper_artifacts.py", "--config", $Config)
)

foreach ($commandArgs in $commands) {
    Write-Host ""
    Write-Host (">> python " + ($commandArgs -join " "))
    & python @commandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($commandArgs -join ' ')"
    }
}

Write-Host ""
Write-Host "Final paper artifacts rebuilt successfully."
