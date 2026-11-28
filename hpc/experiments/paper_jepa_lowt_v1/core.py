"""Shared low-T spatial JEPA data, checkpoint, and unmasked AE API."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("LSS_PROJECT_ROOT", CODE_ROOT)).resolve()
os.environ.setdefault("LSS_PROJECT_ROOT", str(ROOT))
_METAFORGE = [ROOT.parent / "lss-dependencies/MetaForge/src",
              ROOT.parent / "MetaForge/src"]
_METAFORGE = [path for path in _METAFORGE if path.is_dir()]
if len(_METAFORGE) != 1:
    raise RuntimeError("Expected one pinned MetaForge source directory")
if hashlib.sha256((_METAFORGE[0] / "legacy_graph_utils.py").read_bytes()).hexdigest() != "8b7a79fc790ae2c0650aeb7e2c1dc47bcc302fb53c4aaac3b11b83e8d680d07a":
    raise ValueError("Pinned MetaForge graph helper changed")
sys.path[:0] = [str(CODE_ROOT / "src"), str(CODE_ROOT), str(_METAFORGE[0])]
from lss.dynamics import spatial_jepa_lowt as SPATIAL
from lss.dynamics._compat.experiment import _autoencoder_class
from lss.dynamics.experiment import resolve_train_val_test
from lss.dynamics.training import decode_latent_to_graph

CODE = Path(__file__).resolve().parent
P = json.loads((CODE / "protocol.json").read_text())
OUT = ROOT / "notebooks/results/paper_jepa_lowt_v1"
SOURCES = tuple(P["sources"])
_PREPARED = {}


def sha(path: Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pending.replace(path)


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    torch.save(value, pending)
    pending.replace(path)


def checked(path: Path, expected: str) -> None:
    if sha(path) != expected:
        raise ValueError(f"Frozen input hash changed: {path}")


def study_spec(study: str) -> dict:
    if study not in P["studies"]:
        raise ValueError(f"Unknown low-T study: {study}")
    return P["studies"][study]


def _ids(study: str, split: str) -> list[int]:
    spec = study_spec(study)
    if split == "train":
        definition = spec["train_ids"]
    elif split == "validation":
        definition = spec["validation_ids"]
    elif split == "heldout" and study == "one":
        definition = spec["heldout_ids"]
    elif split in ("calibration", "evaluation") and study == "forty":
        definition = spec[f"{split}_ids"]
    else:
        raise ValueError(f"Split {split} is not declared for {study}")
    if study == "one" and split == "train":
        return [0]
    if study == "one" and split == "validation":
        return list(definition)
    if study == "forty" and split == "train":
        return [*range(0, 20), *range(40, 60)]
    return list(range(definition[0], definition[1] + 1))


def _manifest() -> dict:
    path = ROOT / P["data_manifest"]
    checked(path, P["data_manifest_sha256"])
    manifest = json.loads(path.read_text())
    if manifest["status"] != "complete" or manifest["cached_prefix_frames"] != 500:
        raise ValueError("Low-T cache manifest is incomplete")
    return manifest


@lru_cache(maxsize=1)
def _data_paths() -> dict[str, Path]:
    manifest = _manifest()
    paths = {}
    for source in SOURCES:
        entry = manifest["datasets"][source]
        path = ROOT / "notebooks/results/mini_temperature200_frames500/data" / Path(entry["cache_path"]).name
        checked(path, entry["cache_sha256"])
        paths[source] = path
    return paths


def _warm_entry(study: str, seed: int) -> tuple[dict, Path]:
    spec = study_spec(study)
    if seed not in spec["seeds"]:
        raise ValueError(f"Undeclared {study} seed {seed}")
    entry = spec["warm"][str(seed)]
    path = ROOT / entry["checkpoint"]
    checked(path, entry["sha256"])
    checked(path.parent / "recipe.json", entry["recipe_sha256"])
    return entry, path


def _warm_bundle(study: str, seed: int, device):
    entry, path = _warm_entry(study, seed)
    bundle = torch.load(path, map_location=device, weights_only=False)
    recipe = json.loads((path.parent / "recipe.json").read_text())
    params = {**recipe["config"], **bundle["params"], **bundle["source_spec"]}
    if params["latent_dim"] != 2 or params["autoencoder_model"] != "message_passing_reference16":
        raise ValueError("Warm AE architecture changed")
    stats = bundle["stats"]
    keys = ("target_mean", "target_std", "node_feature_mean", "node_feature_std",
            "edge_mean", "edge_std", "ref_edge_mean", "ref_edge_std")
    norm = {key: stats[key].to(device) for key in keys}
    return entry, bundle, params, norm


def load_warm(study: str, seed: int, device="cpu"):
    entry, bundle, params, norm = _warm_bundle(study, seed, device)
    cls = _autoencoder_class(params["autoencoder_model"])
    ae = cls(pos_dim=2, node_feature_dim=2, edge_dim=4,
             hidden_size=int(params["hidden_size"]), latent_dim=2,
             latent_tokens=int(params["latent_tokens"]), reconstruction_dim=2,
             message_passing_steps=int(params["message_passing_steps"])).to(device)
    ae.set_edge_normalization(norm["edge_mean"], norm["edge_std"],
                              norm["ref_edge_mean"], norm["ref_edge_std"])
    ae.load_state_dict(bundle["ae_state_dict"], strict=True)
    ae.edge_mode = "compact_stored"
    SPATIAL.S.widen_node_input(ae)
    ae.eval().requires_grad_(False)
    return ae, norm, {"warm_ae_sha256": entry["sha256"],
                      "warm_recipe_sha256": entry["recipe_sha256"], "params": params}


def selected_folder(study: str, seed: int) -> Path:
    study_spec(study)
    return OUT / f"{study}_s{seed}"


def load_selected(study: str, seed: int, device="cpu"):
    warm, norm, warm_receipt = load_warm(study, seed, device)
    folder = selected_folder(study, seed)
    receipt = json.loads((folder / "ae_selected_frozen.json").read_text())
    if receipt["warm_ae_sha256"] != warm_receipt["warm_ae_sha256"]:
        raise ValueError("Selected checkpoint warm source changed")
    path = folder / "selected_ae.pt"
    checked(path, receipt["selected_ae_sha256"])
    state = torch.load(path, map_location=device, weights_only=False)
    if state["epoch"] != receipt["selected_epoch"]:
        raise ValueError("Selected epoch changed")
    if state["protocol_sha256"] != sha(CODE / "protocol.json"):
        raise ValueError("Selected checkpoint protocol changed")
    warm.load_state_dict(state["ae_state_dict"], strict=True)
    warm.eval().requires_grad_(False)
    return warm, norm, receipt


@lru_cache(maxsize=2)
def load_split(study: str, split: str):
    ids = _ids(study, split)
    paths = _data_paths()
    results = []
    for source in SOURCES:
        component = {"name": source, "label": source, "path": str(paths[source]),
                     "train_count": 0, "val_count": len(ids),
                     "split_indices": {"train": [], "val": ids, "test": []}}
        spec = {"name": source, "label": source, "path": str(paths[source]),
                "dataset_name": source, "source_name": source,
                "dataset_mixture": [component], "coordinate_normalization": "position_normalization"}
        params = {"pos_dim": 2, "node_feature_mode": "normalized_delta",
                  "edge_mode": "compact_stored", "split_seed": 123}
        _, sims, _, _ = resolve_train_val_test(spec, params, split_seed=123)
        if [int(sim[0].source_sim_id) for sim in sims] != ids:
            raise ValueError(f"Low-T {source}/{split} identities changed")
        for sim in sims:
            if len(sim) != 500 or any(int(frame.time) != 200 * t for t, frame in enumerate(sim)):
                raise ValueError(f"Low-T cadence changed: {source}/{sim[0].source_sim_id}")
            if any(float(frame.temperature_K) != P["temperature_K"] for frame in sim):
                raise ValueError(f"Low-T temperature changed: {source}/{sim[0].source_sim_id}")
        results.extend(sims)
    return results


def unmasked_latent(ae, norm, sim, frame: int) -> torch.Tensor:
    if not 0 <= frame < 500:
        raise ValueError("Frame outside stored low-T trajectory")
    key = (id(ae), id(sim))
    if key not in _PREPARED:
        h0, edges = SPATIAL.prepared(ae, norm, [sim])
        _PREPARED[key] = (ae, sim, h0, edges)
    _, _, h0, edges = _PREPARED[key]
    return SPATIAL.unmasked_latent(ae, norm, [sim], h0, edges, (0, frame))


def reconstruct_frame(ae, norm, sim, frame: int):
    device = next(ae.parameters()).device
    with torch.no_grad():
        z = unmasked_latent(ae, norm, sim, frame)
        return decode_latent_to_graph(ae, sim, z, frame, pos_dim=2,
                                      ae_target_mode="normalized_delta", normalizers=norm,
                                      device=device)
