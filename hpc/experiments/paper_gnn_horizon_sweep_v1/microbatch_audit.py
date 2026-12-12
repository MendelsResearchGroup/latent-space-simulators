"""Bounded prefit speed, gradient, and memory check for clean H1/H4/H8."""
from hpc.experiments.paper_gnn_horizon_sweep_v1.run import configure
from hpc.experiments.paper_gnn_5090_repeats_v1.microbatch_audit import main as audit_main

if __name__=='__main__':
    configure()
    audit_main()
