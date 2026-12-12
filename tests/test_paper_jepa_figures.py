"""Check the plotted lower-p direction against the frozen engineering design."""

import json
import importlib.util
from pathlib import Path

import numpy as np


def test_network_90_lower_p_arrows_match_frozen_design():
    root = Path(__file__).resolve().parents[1]
    module_path = root / "src/lss/engineering/paper_jepa_figures.py"
    spec = importlib.util.spec_from_file_location("paper_jepa_figures", module_path)
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    fixture = json.loads((root / "tests/fixtures/paper_jepa_network_90_lower_p.json").read_text())
    ranking = {"vectors": {"between": fixture["ranking_vectors"]}}
    vectors = figures.lower_p_between_vectors(ranking)
    requested = np.asarray(fixture["frozen_lower_p_requested_delta_xy"])
    np.testing.assert_allclose(requested, fixture["radius"] * fixture["geometry_factor"] * vectors)

    exported = json.loads((root / "notebooks/engineering/paper_jepa/figures/jepa_edit_directions_and_nodes_source_data.json").read_text())
    assert exported["between_selected_node_ids_zero_based"] == fixture["selected_node_ids_zero_based"]
    np.testing.assert_allclose(exported["between_lower_p_unit_vectors"], vectors)
