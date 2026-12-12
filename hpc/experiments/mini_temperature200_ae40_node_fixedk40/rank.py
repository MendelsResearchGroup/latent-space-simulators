"""Reuse the frozen independent AE40 rank route on 30 additional node originals."""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
JOINT=ROOT/'hpc/experiments/mini_temperature200_ae40_node_joint10'
RANK=Path(__file__).with_name('rank_independent.py')
OUT=ROOT/'notebooks/results/mini_temperature200_ae40_node_fixedk40'
FRESH=(80,)+tuple(range(91,120))

def main(indices):
    if not indices or len(set(indices))!=len(indices) or any(i not in FRESH for i in indices):
        raise ValueError('Rank batch must contain distinct approved IDs80,91–119 only')
    sys.path.insert(0,str(JOINT))
    spec=importlib.util.spec_from_file_location('fixedk40_independent_rank',RANK)
    rank=importlib.util.module_from_spec(spec);spec.loader.exec_module(rank)
    rank.OUT=OUT;rank.IDS=FRESH
    for index in indices:
        rank.main(index)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--indices',required=True)
    args=parser.parse_args()
    main(tuple(int(token) for token in args.indices.split(':')))
