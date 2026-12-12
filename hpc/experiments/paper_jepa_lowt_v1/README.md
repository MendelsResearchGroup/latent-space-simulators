# Low-temperature spatial JEPA paper fits

`protocol.json` freezes the AE1 and AE40 cohorts, model seeds, objective, source-balanced optimization, and response-blind validation rule. The new objective module in `src/lss/dynamics/spatial_jepa_lowt.py` reuses the existing spatial mask and graph-isolated pooling implementation. The warm AEs and 500-frame data caches are hash-checked against the historical low-temperature manifest. No mixed-temperature data or response labels enter training or AE selection.

After the documented PC SSH agent is available, push `src/lss/dynamics/spatial_jepa_lowt.py` and this experiment directory with `./tools/remote.py push`. Run `./tools/remote.py status` before reserving the GPU. Submit the four fits serially under one GPU reservation:

```bash
./tools/remote.py submit --name paper_jepa_lowt_v1_train --gpu -- -m hpc.experiments.paper_jepa_lowt_v1.train --all
```

The order is AE1 seeds 123, 456, 786, then AE40 seed 123. Completed fits are skipped only after checking their selected checkpoint and recipe hashes. An incomplete fit resumes from its atomic epoch checkpoint if its recipe and initial scales match. Each fit writes `notebooks/results/paper_jepa_lowt_v1/{one,forty}_sSEED/selected_ae.pt`, `ae_selected_frozen.json`, history, validation metrics, scale and recipe receipts, and `ae_completed.json`. Epoch 0 is eligible and recorded as unchanged if selected.

Once all AE1 fits have `ae_completed.json`, Figure 1 evaluation uses `one.py`. Once the AE40 fit is complete, Figure 2 evaluation uses `two.py`. Execute each on the PC through the shared CPU command, for example:

```bash
./tools/remote.py submit --name paper_jepa_lowt_v1_one -- -m hpc.experiments.paper_jepa_lowt_v1.one
./tools/remote.py submit --name paper_jepa_lowt_v1_two -- -m hpc.experiments.paper_jepa_lowt_v1.two
```

Figure 2 freezes calibration-only mixture directions and latent-time templates before loading evaluation IDs. Both evaluators keep all declared identities, including invalid endpoints. IDs 120 and above are outside this study. The full selected checkpoints must freeze before their corresponding evaluator runs.

After Figure 2 completes, `shape_plot.py` renders its frozen fixed-ID overlays from `two_evaluation/plot_curves.csv` and `coefficients_frozen.json`; it does not fit another model or read evaluation scores for selection.
