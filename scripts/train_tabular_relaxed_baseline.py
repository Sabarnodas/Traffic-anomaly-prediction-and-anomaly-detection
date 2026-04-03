from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from traffic_anomaly.pipelines.train_tabular_relaxed_baseline import main


if __name__ == "__main__":
    main()
