from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _test_metrics(summary: dict) -> dict:
    return summary["metrics"]["test"]


def _naive_test_metrics(summary: dict) -> dict:
    return summary["metrics"]["naive_last_value_test"]


def _relative_improvement(summary: dict) -> dict[str, float]:
    model = _test_metrics(summary)
    naive = _naive_test_metrics(summary)
    return {
        metric: float((naive[metric] - model[metric]) / naive[metric])
        for metric in ("mae", "rmse", "mape")
        if naive[metric] != 0
    }


def compare_stgcn_regimes(
    complete_path: str | Path = "reports/stgcn_training_summary.json",
    relaxed_path: str | Path = "reports/stgcn_relaxed_training_summary.json",
    output_path: str | Path = "reports/stgcn_regime_comparison.json",
) -> dict:
    complete = _load_json(complete_path)
    relaxed = _load_json(relaxed_path)

    comparison = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": "Absolute metrics are not directly comparable because the complete-window and relaxed-window models were trained on different graph windows and node sets. Relative lift over each window's naive baseline is the fairer comparison.",
        "complete_window": {
            "training": complete["training"],
            "test": _test_metrics(complete),
            "naive_test": _naive_test_metrics(complete),
            "relative_improvement_vs_naive": _relative_improvement(complete),
        },
        "relaxed_window": {
            "training": relaxed["training"],
            "test": _test_metrics(relaxed),
            "naive_test": _naive_test_metrics(relaxed),
            "relative_improvement_vs_naive": _relative_improvement(relaxed),
        },
    }

    Path(output_path).write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    comparison = compare_stgcn_regimes()
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
