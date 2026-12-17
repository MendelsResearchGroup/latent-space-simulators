# Spatial JEPA representations connect mechanical response, prediction and network engineering

[Read the revised manuscript](paper.pdf) or [edit its LaTeX source](main.tex).

Use `main.tex` as the Overleaf main document. It sets up the document and loads the [section files](sections/). The four results subsections have separate files in [sections/results](sections/results/), and the manuscript's cited references are in [sections/references.tex](sections/references.tex). The `figures/` directory contains the included PDFs and the editable architecture diagram. The revision uses the spatial JEPA architecture throughout, with separate study-specific trained checkpoints and explicitly labelled original-AE controls.

The opening figure shows the encoder, reference features, decoder and latent propagator. The main figures retain the original plotting layouts, populated with spatial-JEPA results: initial-response association, strain-mixture paths, reconstruction and autonomous prediction, and directional intervention. AE comparisons are supplementary. Physical deformation and the comparison with a shared time template are shown in the main text; thermal forecasting includes observed-versus-predicted physical responses. Bend residuals, negative early-frame forecasting scores, control comparisons, and horizon curves remain supplementary.

Engineering reports frozen gradient-guided edits and matched random-node controls. At a 10% maximum node displacement relative to mean original spring rest length, 40/40 guided designs are valid and 38/40 lower the physical response. The amplitude was selected for reporting after inspecting the frozen dose sweep. The main engineering figures restore the original 5% within/between layouts; the separate 10% outcomes and dose sweep are supplementary. Multistep optimization toward a prescribed response is future work.

`source_manifest.json` maps frozen research artifacts to portable tables in `source_data/`, with SHA-256 hashes. These identify the sources, splits, seeds, validity counts and selection boundaries; they do not replace the full checkpoints or simulation archive.

Build with `tectonic main.tex` (then copy `main.pdf` to `paper.pdf`) or use a standard LaTeX installation. Historical figures and manuscript claims remain available in Git history.

The December review reports all three initial-response seeds, the paired thermal error decomposition, and gradient rankings against the frozen node edits. Figure 7D uses the lower-response polarity of the network 90 design. The width study is recorded separately in the research repository.
