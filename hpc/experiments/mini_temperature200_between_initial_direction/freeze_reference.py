"""Freeze unchanged original ID89/118 inputs before acquiring their precision dumps."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from common import ACQUISITION, EARLY, OUT, PRIOR, ROOT, declared_protocol, dump, sha

HERE = Path(__file__).resolve().parent
IDS = (89, 118)


def main() -> None:
    if ACQUISITION.exists():
        raise FileExistsError("Reference acquisition was already frozen or started")
    protocol = declared_protocol()
    sys.path.insert(0, str(ROOT))
    from hpc.experiments.mini_temperature200_early_path.prepare import script_for
    prior_source = EARLY / "code_snapshot/prepare.py"
    live_source = ROOT / "hpc/experiments/mini_temperature200_early_path/prepare.py"
    if sha(prior_source) != sha(live_source):
        raise ValueError("Prior frozen original-script recipe differs from active source")
    networks = {}
    frozen = ACQUISITION / "frozen_inputs"
    frozen.mkdir(parents=True)
    for index in IDS:
        source = protocol["inputs"]["selected_original_sources"][str(index)]
        for name in ("original_network", "original_script", "cached_graph"):
            entry = source[name]
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError(f"Original input changed: {index}/{name}")
        script = Path(source["original_script"]["path"]).read_text()
        if script.count(str(source["thermal_seed"])) < 2:
            raise ValueError(f"Original thermal seed changed: {index}")
        path = frozen / str(index)
        path.mkdir()
        shutil.copy2(source["original_network"]["path"], path / "network.lmp")
        (path / "in.compression").write_text(script_for(script, []))
        networks[str(index)] = {
            "trajectory_id": index, "source": "stiffness_low",
            "thermal_seed": source["thermal_seed"],
            "original_network": source["original_network"],
            "original_script": source["original_script"],
            "cached_trajectory": source["cached_graph"],
            "frozen_network": {"path": str(path / "network.lmp"),
                               "sha256": sha(path / "network.lmp")},
            "frozen_script": {"path": str(path / "in.compression"),
                              "sha256": sha(path / "in.compression")},
        }
        if networks[str(index)]["frozen_network"]["sha256"] != \
           source["original_network"]["sha256"]:
            raise ValueError("Original network copy changed")
    acquisition_protocol = {
        "status": "frozen_before_original_reference_acquisition",
        "purpose": "Unchanged full-precision original references for fixed middle-p IDs89/118; no intervention or response-based replacement",
        "parent_protocol_sha256": sha(OUT / "protocol.json"),
        "network_ids": list(IDS), "networks": networks,
        "expected_frames": 101, "dump_every_md_steps": 200,
        "recipe": "frozen early_path script_for(original, []): unchanged minimization/equilibration/thermal seeds, add %.17g dump precision, compression run20000 after reset_timestep0, zero bond edits",
        "resources": protocol["resources"]["reference"],
        "dependencies": {
            "prior_script_recipe_sha256": sha(prior_source),
            "prior_physical_runner_sha256": sha(EARLY / "code_snapshot/run.py"),
            "prior_original_reference_runner_sha256": sha(PRIOR / "reference_acquisition/code_snapshot/run_reference.py"),
            "prior_physical_helper_sha256": sha(EARLY / "code_snapshot/run_physical.py"),
        },
    }
    dump(ACQUISITION / "protocol.json", acquisition_protocol)
    snapshot = ACQUISITION / "code_snapshot"
    snapshot.mkdir()
    files = []
    for name in ("common.py", "freeze_reference.py", "run_reference.py",
                 "submit_reference.py", "reference.pbs"):
        shutil.copy2(HERE / name, snapshot / name)
        files.append({"path": name, "sha256": sha(snapshot / name)})
    dump(ACQUISITION / "source_manifest.json", {
        "snapshot_root": "code_snapshot", "files": files,
        "parent_protocol_sha256": sha(OUT / "protocol.json"),
        "protocol_sha256": sha(ACQUISITION / "protocol.json"),
    })
    print(json.dumps({"protocol_sha256": sha(ACQUISITION / "protocol.json"),
                      "source_manifest_sha256": sha(ACQUISITION / "source_manifest.json")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
