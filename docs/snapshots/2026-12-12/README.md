# Research snapshot · 12 December 2026

The Git tag `research-2026-12-12` identifies this checkout. The
[revised manuscript](https://github.com/alex-zhilkin/latent-space-simulators-paper/tree/f6c8e6a75028544ba43898c310ab0b22b27a5bf4)
is a separate Git repository at `paper_spatial_jepa_revision/`. Its
`source_manifest.json` links 49 source artifacts and 14 figures. The older
`notebooks/latent_space/paper/` draft uses different studies.

## What is preserved

- Git contains the experiment source, notebooks, logs, paper tables, selection
  records and physical verification summaries. The [experiment index](../../../notebooks/latent_space/experiment_results_index.md)
  records study-specific seeds, failures, selection boundaries and metrics.
- [Inventory](inventory.json) counts 62,434 paths. [SHA-256 checksums](artifacts.sha256.gz)
  cover the PC's retained result trees, engineering runs and local planar GIFs,
  the sibling mixed-temperature dataset and supporting dependency source files.
  Paths start at the project root. Symlinks are hashed by content, so byte
  totals can count shared files more than once. Caches of Python bytecode
  and lock files are excluded.
- [Environment](environment.json) records the PC interpreter, observed package
  versions and LAMMPS digest at snapshot time. Refer to each run's receipts
  for the original environment. The archived migration scripts in
  `tools/past_experiments/pc_migration/` are historical records.

On the PC, verify the full snapshot without fitting models or running physics.

```bash
./tools/remote.py exec -- /home/alexz/miniconda3/envs/modular-network-simulator/bin/python -B tools/check_project.py --hash-data
```

This checks notebook syntax and file contents. A fresh clone alone cannot
run every historical study. Current data stays in `../lss-data/` and dependency
sources in `../lss-dependencies/`. Some saved links require the original
`/home/alexz/latent-space-simulators` layout. Historical inputs absent from
the PC and Git still require their upstream archives.

## Recovery

The private PC directory `/home/alexz/lss-archives/2026-12-12-pre-cleanup/`
contains the [checksummed originals](backup.sha256). `history.bundle` retains
the original main history through `d359b2a0c41fb41894be37a89eba51370ad6338a`.
`paper.bundle` retains the paper history. `checkout.tar` preserves the
pre-cleanup working files, including ignored local runs and uncommitted work.
It excludes Git metadata, protected settings directories and sibling datasets.
Extract into an empty directory, away from active runs.

```bash
archive=/home/alexz/lss-archives/2026-12-12-pre-cleanup
git clone "$archive/history.bundle" restored-history
git clone "$archive/paper.bundle" restored-paper
mkdir restored-files
tar -xf "$archive/checkout.tar" -C restored-files
```

The original checkout had 11,397 absent historical result files. Retrieve
individual archived tables with `git show d359b2a0:path/to/file`. The snapshot
restores the seed-456 marker required by the paper, the planar study summary
and the five-seed tables. The missing five-seed window table was assembled
from eight hash-verified shards in the order used by
[`collect_five_seed_pratio.py`](../../../tools/analysis/collect_five_seed_pratio.py).
Its 3,200 rows match the receipt count. No simulations were rerun.

The 80 cumulative progress files for the two completed low-temperature
engineering runs were checked row by row against the final results before
removal. The full 1,800 and 3,560 condition records, including failures,
remain on the PC. The paper's 10% subset is separate from the full dose sweep.
