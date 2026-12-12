"""Postfit validation-loss versus response association; never used to select."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/rg/mendels_prj/alexander.z/latent-space-simulators")
OUT = ROOT / "notebooks/results/mixed200_reduced_rich_prop"
P = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text())


def main():
    rows = []
    for arm in P["arms"]:
        for seed in P["seeds"]:
            folder = OUT / f"{arm}_s{seed}"
            if not (folder / "completed.json").exists():
                continue
            checks = json.loads((folder / "validation_history.json").read_text())
            for source in P["sources"]:
                pairs = []
                for check in checks:
                    if not check["eligible"]:
                        continue
                    table = pd.read_csv(folder / "validation" / f"epoch_{check['epoch']:03d}" / "source_horizon_summary.csv")
                    item = table[(table.source == source) & (table.horizon == 200)].iloc[0]
                    assert int(item.valid) == int(item.total) == 20
                    pairs.append({"epoch": check["epoch"], "one_step": check["one_step_by_source"][source],
                                  "k16": check["k16_by_source"][source], "r2": float(item.p_ratio_r2)})
                data = pd.DataFrame(pairs)
                for loss in ("one_step", "k16"):
                    usable = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[loss, "r2"])
                    sufficient = len(usable) >= 2 and usable[loss].nunique() > 1 and usable.r2.nunique() > 1
                    rows.append({"arm": arm, "seed": seed, "source": source,
                                 "loss": loss, "eligible_checks": len(data),
                                 "finite_pairs": len(usable),
                                 "first_epoch": int(usable.epoch.min()) if len(usable) else None,
                                 "last_epoch": int(usable.epoch.max()) if len(usable) else None,
                                 "pearson_loss_vs_h200_r2": float(usable[loss].corr(usable.r2, method="pearson")) if sufficient else None,
                                 "spearman_loss_vs_h200_r2": float(usable[loss].corr(usable.r2, method="spearman")) if sufficient else None,
                                 "status": "valid" if sufficient else "insufficient_or_constant"})
    result = pd.DataFrame(rows)
    assert len(result) == sum((OUT / f"{arm}_s{seed}" / "completed.json").exists()
                              for arm in P["arms"] for seed in P["seeds"]) * len(P["sources"]) * 2
    result.to_csv(OUT / "validation_loss_vs_rollout_r2.csv", index=False)


if __name__ == "__main__":
    main()
