# Latent-space simulators

Graph encoders, latent dynamics and gradient-guided design for mechanical networks.

| Start here | Contents |
| --- | --- |
| [Manuscript](paper/) · [PDF](paper/paper.pdf) | Sectioned LaTeX source, figures, and supporting data |
| [Spatial JEPA dynamics](notebooks/dynamics/paper_jepa/) | Initial association, low-temperature rollout, thermal prediction and deformation paths |
| [Spatial JEPA engineering](notebooks/engineering/paper_jepa/) | Frozen intervention and control comparisons |
| [Experiment index](notebooks/latent_space/experiment_results_index.md) | Training recipes, cohorts, selection rules, failures and physical metrics |
| [JEPA review](docs/research/jepa_review.md) | Paired forecasts, gradient rankings and limits of the evidence |
| [Research snapshot](docs/snapshots/2026-12-12/README.md) | Recorded environment, artifact checksums, manuscript revision and recovery |
| [Project map](docs/project_structure.md) | Shared code, notebooks and historical studies |

Use the [PC environment](docs/remote_pc.md) for research jobs. From the repository
root, run this source and notebook syntax check with Python 3.10+ and IPython.

```bash
python3 -B tools/check_project.py
```

Git includes code, notebooks and selected evidence. Full trajectories, model
weights and simulation archives live on the research PC. See the snapshot
before trying to execute a notebook in a fresh clone.
