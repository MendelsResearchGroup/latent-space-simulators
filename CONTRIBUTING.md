# Working with the research code

Follow [the repository instructions](AGENTS.md), [project structure](docs/project_structure.md)
and [PC workflow](docs/remote_pc.md). Consult the [experiment index](notebooks/latent_space/experiment_results_index.md)
and study logs before scheduling work. Edit notebook cells directly and keep shared
logic in `src/lss/`.

Keep response observables out of inputs and training losses. Predeclare the
validation rollout selection rule for propagators and freeze checkpoints before
held-out evaluation. Preserve historical selection rules. For design work,
follow the [engineering protocol](docs/research/engineering_goal.md).

Keep frozen files and job identities at their recorded paths. New run directories
are ignored by default. Explicitly add reviewed recipes, receipts and compact
result tables when recording new evidence. Check the staged paths and sizes
before committing. Never add an entire run directory by force.
