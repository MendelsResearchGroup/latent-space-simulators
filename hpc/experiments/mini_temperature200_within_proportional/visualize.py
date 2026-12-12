"""Display both predeclared allocation methods at matched achieved budgets."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
plot_path = ROOT / "src/lss/engineering/proportional_plots.py"
# Load the pure plotting module without engineering's simulation-backend imports.
spec = importlib.util.spec_from_file_location("proportional_plots", plot_path)
plotting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plotting)
allocation_comparison = plotting.allocation_comparison

OUT = ROOT / "notebooks/results/mini_temperature200_within_proportional"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    for name in ("protocol", "frozen_designs", "source_manifest"):
        if sha(OUT / f"{name}.json") != summary[f"{name}_sha256"]:
            raise ValueError(f"Changed frozen input: {name}")
    for name in ("physical_results", "logical_results", "paired_results"):
        if sha(OUT / f"{name}.csv") != summary[f"{name}_sha256"]:
            raise ValueError(f"Changed collected input: {name}")
    pairs = pd.read_csv(OUT / "paired_results.csv")
    physical = pd.read_csv(OUT / "physical_results.csv")
    originals = physical.loc[physical.arm == "baseline_reused"]
    original_p = dict(zip(originals.trajectory_id, originals.p_boundary_fit_80_100))
    directory = OUT / "visualizations"
    directory.mkdir(exist_ok=True)
    manifest = {"script_sha256": sha(__file__),
                "plot_helper_sha256": sha(ROOT / "src/lss/engineering/proportional_plots.py"),
                "summary_sha256": sha(OUT / "summary.json"),
                "paired_results_sha256": sha(OUT / "paired_results.csv"), "figures": {}}
    for metric in ("p", "q"):
        fig = allocation_comparison(pairs, original_p, metric)
        path = directory / f"matched_allocation_{metric}_all64.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        manifest["figures"][metric] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["figures"]))


if __name__ == "__main__":
    main()
