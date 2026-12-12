"""Run a clean horizon sweep through the audited frozen RTX5090 GNN fit."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from hpc.experiments.paper_gnn_5090_repeats_v1 import run as parent
from lss.dynamics.gnn_tuning import autonomous_position_loss

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[2]
OUT=ROOT/'notebooks/results/paper_gnn_horizon_sweep_v1'
PROTOCOL=json.loads((CODE/'protocol.json').read_text())

def configure():
    if parent.sha(parent.CODE/'protocol.json')!=PROTOCOL['parent_protocol_sha256']:
        raise ValueError('Parent frozen protocol changed')
    parent.P={**parent.P,'study':PROTOCOL['study'],
              'config_order':list(PROTOCOL['new_configs']),
              'configs':PROTOCOL['new_configs']}
    parent.CODE=CODE
    parent.OUT=OUT
    parent.training_loss=autonomous_position_loss
    return parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',choices=tuple(PROTOCOL['new_configs']),required=True)
    parser.add_argument('--seed',type=int,choices=PROTOCOL['seeds'],required=True)
    args=parser.parse_args()
    runner=configure()
    runner.fit(args.config,args.seed)

if __name__=='__main__':main()
