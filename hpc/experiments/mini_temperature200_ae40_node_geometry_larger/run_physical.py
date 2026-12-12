"""Verify the larger frozen node-edit cohort with the established 51-frame runner."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_geometry_larger'
path=ROOT/'hpc/experiments/mini_temperature200_ae40_node_geometry/run_physical.py'
spec=importlib.util.spec_from_file_location('ae40_node_geometry_prior_physical',path)
legacy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
legacy.OUT=OUT
legacy.shared.OUT=OUT
legacy.shared.RUNS=OUT/'runs'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--index',type=int,required=True)
    legacy.main(parser.parse_args().index)
