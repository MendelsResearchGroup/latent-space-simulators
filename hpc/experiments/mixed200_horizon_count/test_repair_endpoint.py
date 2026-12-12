"""Narrow saved-row regression for the post-fit endpoint correction."""
from __future__ import annotations

import unittest

import pandas as pd

from lss.dynamics.response_metrics import scalar_prediction_metrics
from repair_endpoint import OUT, STUDY


class EndpointRepairTest(unittest.TestCase):
    def test_saved_rows_define_nonempty_endpoint_score(self) -> None:
        tag = "n20_h100_d2_s123"
        frames = pd.read_csv(STUDY / tag / "development/per_network_frame.csv")
        repaired = pd.read_csv(OUT / f"{tag}_source_horizon.csv")
        selected = frames.loc[
            (frames["source"] == "node_mixed")
            & (frames["mode"] == "autonomous_delta_mlp")
            & (frames["frame"] == 100)
        ]
        expected = scalar_prediction_metrics(selected.true_endpoint_p_ratio, selected.pred_endpoint_p_ratio)
        row = repaired.loc[
            (repaired["source"] == "node_mixed")
            & (repaired["mode"] == "autonomous_delta_mlp")
            & (repaired.eval_horizon == 100)
        ].iloc[0]
        self.assertEqual(len(selected), 40)
        self.assertEqual(int(row.endpoint_total), 40)
        self.assertEqual(int(row.endpoint_valid), expected["valid"])
        self.assertAlmostEqual(float(row.endpoint_p_ratio_r2), expected["p_ratio_r2"], places=13)


if __name__ == "__main__":
    unittest.main()
