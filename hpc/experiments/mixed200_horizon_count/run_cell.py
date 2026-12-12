"""Run one immutable PBS array cell: fit, then evaluate its frozen checkpoints."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


code = Path(os.environ["LSS_CODE_ROOT"])
cells = json.loads((code / "cells.json").read_text())
index = int(os.environ["PBS_ARRAY_INDEX"])
cell = cells[index]
arguments = ["--count", str(cell["count"]), "--horizon", str(cell["horizon"]),
             "--latent-dim", str(cell["latent_dim"]), "--seed", str(cell["seed"])]
for script in ("train.py", "evaluate.py"):
    subprocess.run([sys.executable, "-u", str(code / script), *arguments], check=True)
