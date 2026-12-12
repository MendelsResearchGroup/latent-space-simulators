"""Collect larger node edits using the established physical and planar audits."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry_larger'
path=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry/collect.py'
spec=importlib.util.spec_from_file_location('ae40_node_geometry_prior_collector',path)
legacy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
legacy.OUT=OUT
legacy.previous.OUT=OUT

if __name__=='__main__':
    legacy.main()
