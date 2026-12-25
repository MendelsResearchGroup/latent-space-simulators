"""Export a raw mini-network chunk's original graph for low-T verification."""

from pathlib import Path
import sys

import torch


META_SRC = Path(__file__).resolve().parents[3].parent / "MetaForge/src"
sys.path.insert(0, str(META_SRC))

from auxetic.compression import CompressionRunConfig, compression_lammps_script
from auxetic.thermal import unique_undirected_graph
from auxetic.utils import write_network


def write_original(chunk: Path, folder: Path, index: int) -> None:
    """Write pristine ``network.lmp`` and ``in.compression`` into an empty folder.

    ``index`` is the planned physical ID and fixes the thermal seed. The
    script uses 20,000 equilibration and 299,800 compression steps, sampled
    every 200 steps, matching the original low-temperature source template.
    """
    chunk = Path(chunk)
    folder = Path(folder)
    if not chunk.is_file():
        raise FileNotFoundError(chunk)
    if not folder.is_dir() or any(folder.iterdir()):
        raise ValueError(f"output folder must exist and be empty: {folder}")
    if not isinstance(index, int) or index < 0:
        raise ValueError("index must be a nonnegative integer")
    frames = torch.load(chunk, map_location="cpu", weights_only=False)
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"chunk has no graph frames: {chunk}")
    graph = unique_undirected_graph(frames[0])
    write_network(folder, graph, mass=1e6, angles=0., box=graph.box)
    config = CompressionRunConfig(seed=904298 + index, strain=.02998,
                                  trajectory_frames=1500)
    if (config.equilibration_steps, config.compression_steps,
            config.dump_every, config.temperature) != (20000, 299800, 200, 1e-7):
        raise ValueError("physical script recipe changed")
    (folder / "in.compression").write_text(compression_lammps_script(config))
