"""Dispatch one frozen four-cell AE-only array element."""
import json
import os
from pathlib import Path

from run import main


code = Path(os.environ["LSS_CODE_ROOT"])
cells = json.loads((code / "protocol.json").read_text())["cells"]
cell = cells[int(os.environ["PBS_ARRAY_INDEX"])]
main(cell["latent_dim"], cell["target"], cell["train_horizon"])
