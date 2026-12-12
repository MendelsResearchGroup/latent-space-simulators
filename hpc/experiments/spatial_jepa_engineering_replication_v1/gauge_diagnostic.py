"""Read-only image-invariant audit of primary winding failures.

This does not change the predeclared v1 validity rows or summaries.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

from hpc.experiments.spatial_jepa_engineering_replication_v1 import verify as V
from hpc.experiments.spatial_jepa_engineering_v1 import reaudit_v4 as A


def main():
    out = V.OUT
    path = out / "gauge_diagnostic.json"
    if path.exists():
        raise FileExistsError(path)
    rows_file = out / "condition_results.json"
    frozen_file = out / "global_freeze.json"
    rows = json.loads(rows_file.read_text())
    designs = json.loads(frozen_file.read_text())["designs"]
    by_condition = {d["condition"]: d for d in designs}
    if len(rows) != 150 or len(by_condition) != 50 or {r["frozen_design_sha256"] for r in rows} != {V.V1.sha(frozen_file)}:
        raise ValueError("Incomplete or mismatched primary run")
    A.OUT, A.V = out, V.V1
    flags = [r for r in rows if r.get("reason") == "geometry_invalid"]
    audited = [A.reevaluate(row, by_condition[row["condition"]]) for row in flags]
    V.V1.dump(path, {"purpose": "secondary nearest-image diagnostic only; primary rows unchanged",
                       "primary_conditions_sha256": V.V1.sha(rows_file),
                       "global_freeze_sha256": V.V1.sha(frozen_file),
                       "diagnostic_code_sha256": V.V1.sha(Path(__file__)),
                       "imported_reaudit_v4_sha256": V.V1.sha(Path(A.__file__)),
                       "host": platform.node(), "environment": sys.executable,
                       "flagged": len(flags), "image_invariant_valid": sum(r["valid"] for r in audited),
                       "rows": audited})
    print(f"Primary geometry flags {len(flags)}; image-invariant valid {sum(r['valid'] for r in audited)}", flush=True)


if __name__ == "__main__":
    main()
