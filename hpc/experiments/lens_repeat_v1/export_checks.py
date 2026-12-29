"""Export the supplementary training-set and design checks without model weights."""
import csv
import json
from pathlib import Path
import shutil

from hpc.experiments.lens_repeat_v1.plan import ROOT, RESULTS, OUT, sha, read

PAPER = ROOT / "paper_spatial_jepa_revision/source_data/figure_data/robustness"
PREDICTIONS = RESULTS / "lens_strain_ratio_v1/verified"
DESIGNS = OUT / "design_summary"


def save_csv(name, rows, keys):
    with (PAPER/name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys.split(), lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    protocol = read(OUT/"protocol.json")
    assert sha(OUT/"protocol.json") == read(OUT/"lock.json")["sha256"]
    linear = OUT/"linear"
    files = [OUT/"protocol.json",linear/"results.json",OUT/"lineage/summary.json",
             OUT/"latent_rank/per_fit.csv",PREDICTIONS/"fits.csv",
             PREDICTIONS/"estimates.csv",DESIGNS/"network_results.csv"]
    for folder in (PREDICTIONS, DESIGNS):
        for name, expected in read(folder/"provenance.json")["outputs"].items():
            assert sha(folder / name)==expected
    assert sha(linear/"results.json")==read(linear/"completed.json")["hashes"]["results.json"]
    checks = read(linear/"results.json")
    assert len(checks)==142 and all(r["valid"] for r in checks)
    with (DESIGNS/"network_results.csv").open(newline="") as fp:
        positions=[r for r in csv.DictReader(fp) if r["arm"]=="trained"]
    assert len({(r["pair"],r["source"],r["index"]) for r in positions})==len(positions)==426
    for r in checks:
        match, = [s for s in positions if s["source"]==r["source"] and
                  int(s["index"])==r["index"] and s["pair"]=="p0"]
        assert float(match["box_"+r["arm"]])==r["p_box_ols_10_50"]
    PAPER.mkdir(exist_ok=True)
    save_csv("linear.csv",checks,"source index arm valid p_box_ols_10_50 p_linear p_force_balance")
    save_csv("positions.csv",positions,
             "pair source index valid failure box_original box_edited box_reduction "
             "boundary_original boundary_edited lower converted_positive accepted_steps "
             "cosine top_overlap distance_fraction freeze_sha256 response_sha256")
    for input_path,name in ((PREDICTIONS/"estimates.csv","prediction_summary.csv"),
                            (PREDICTIONS/"fits.csv","prediction_fits.csv"),
                            (OUT/"latent_rank/per_fit.csv","latent_variance.csv"),
                            (OUT/"lineage/summary.json","graph_overlap.json")):
        shutil.copyfile(input_path,PAPER/name)
    training=protocol["splits"]
    training["t0"]={f:list(range(10)) for f in training["p0"]}
    data = dict(split_seed=protocol["split_seed"],seeds=protocol["seeds"],training=training,
        validation=protocol["validation"],evaluation=protocol["evaluation"],
        uncertainty=protocol["uncertainty"],reference_node_family=70,
        selection="AE by validation displacement error. Propagator by the historical bounded validation response.",
        reported_p="Prediction by fractional strains through frame 199. Design by box strain slopes over frames 10–50.",
        archive={str(p.relative_to(ROOT)):sha(p) for p in files},
        outputs={p.name:sha(p) for p in sorted(PAPER.iterdir()) if p.suffix in (".csv",".json")
                 and p.name!="provenance.json"})
    (PAPER/"provenance.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    print("Training and engineering checks", len(positions), len(checks), len(data["outputs"]))


if __name__ == "__main__":
    main()
