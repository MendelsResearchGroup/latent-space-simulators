"""One bounded actual-graph check, isolated from production calibration/ranks."""
from __future__ import annotations

import json
from pathlib import Path

import calibration
import rank

CHECK = rank.OUT / "checks" / "node80_progress_direction"


def main() -> None:
    if CHECK.exists():
        raise FileExistsError(CHECK)
    calibration.OUT = CHECK
    rank.OUT = CHECK
    calibration.main()
    rank.main(80)
    selection_path = CHECK / "stage1/network_00080/selection.json"
    selection = json.loads(selection_path.read_text())
    rank.old.dump(CHECK / "check.json", {
        "scope": "one actual node_low80 target, all declared calibration originals, no physical simulation",
        "calibration_sha256": rank.old.sha(CHECK / "calibration.json"),
        "selection_sha256": rank.old.sha(selection_path),
        "max_zero_edit_parity": max(selection["zero_edit_parity"].values()),
        "finite_difference": selection["finite_difference"],
        "selected_item_ids": selection["selected_item_ids"]})


if __name__ == "__main__":
    main()
