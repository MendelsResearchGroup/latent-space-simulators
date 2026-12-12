"""Final design freezing must preserve the explicitly declared physical protocol."""
import json
from types import SimpleNamespace
import pandas as pd
import pytest
import torch
from lss.engineering.evaluation import freeze_final_designs, verify_frozen_designs
from lss.engineering.optimization import OptimizationConfig


def result(tmp_path):
    bundle=tmp_path/'bundle.pt';bundle.write_bytes(b'frozen-model')
    return SimpleNamespace(original=torch.zeros(2),optimized=torch.ones(2),
        history=pd.DataFrame([{'step':1,'best_score':-.1}]),log_stiffness=torch.zeros(2),position_q=torch.zeros(2,2),
        network=SimpleNamespace(source='depablo_mixed_temp',index=47),
        model=SimpleNamespace(bundle_path=bundle,bundle_sha256='test-model-identity'),
        config=OptimizationConfig(),initial_score=.2,best_score=-.1,steps=1,stop_reason='test',
        geometry_summary={'periodic':True,'continuous_linear_step_check':True})


def test_freeze_keeps_thermal_protocol_explicit(tmp_path):
    dataset=tmp_path/'data.pt';dataset.write_bytes(b'pristine-data')
    protocol={'protocol':'thermal','frames':200,'thermal_seeds':[786,123,456],'feedback_to_optimizer':False}
    folder=tmp_path/'frozen'
    freeze_final_designs(result(tmp_path),folder,dataset_path=dataset,known_case_refactor_verification=False,
                         verification_protocol=protocol)
    recipe=json.loads((folder/'frozen_recipe.json').read_text())
    assert recipe['verification']==protocol
    assert recipe['geometry_constraints']['periodic']
    assert any(path.endswith('/planarity.py') for path in recipe['source_hashes'])
    assert len(recipe['designs'])==2


def test_reid_verifier_refuses_thermal_recipe_before_physics(tmp_path):
    dataset=tmp_path/'data.pt';dataset.write_bytes(b'pristine-data')
    folder=tmp_path/'frozen'
    freeze_final_designs(result(tmp_path),folder,dataset_path=dataset,known_case_refactor_verification=False,
        verification_protocol={'protocol':'thermal','frames':200,'feedback_to_optimizer':False})
    with pytest.raises(ValueError,match='Reid athermal protocol'):
        verify_frozen_designs(folder,tmp_path/'must-not-run-lammps')


def test_reid_rejects_intermediate_crossing_and_keeps_other_design(tmp_path, monkeypatch):
    import numpy as np
    from graph_utils.box import Box
    import lss.engineering.evaluation as ev

    graph = SimpleNamespace(x=torch.tensor([[1., 2.], [4., 2.], [3., 3.], [3., 4.]]),
                            edge_index=torch.tensor([[0, 2], [1, 3]]), box=Box(0, 10, 0, 10, -1, 1))
    data = result(tmp_path)
    data.original = data.optimized = graph
    folder = tmp_path / "frozen"
    freeze_final_designs(data, folder, dataset_path=data.model.bundle_path,
                         known_case_refactor_verification=False, verification_protocol={
                             "protocol": "Reid athermal x compression with y box relaxation",
                             "scale_x": ev.COMPRESSION_SCALE, "increments": 120, "feedback_to_optimizer": False})

    def parse(path, graph):
        xy = graph.x.numpy().copy()
        if path.parent.name == "original" and path.name == "frame_43.dump":
            xy[2, 1] = 1.
        return xy[None], np.array([[[0., 10.], [0., 10.]]]), [graph]

    monkeypatch.setattr(ev, "write_network", lambda *args, **kwargs: None)
    monkeypatch.setattr(ev, "ElasticScript", lambda path: SimpleNamespace(write_to_file=lambda path: None))
    monkeypatch.setattr(ev.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(ev, "_parse_dump", parse)
    monkeypatch.setattr(ev, "calc_p_ratio_rollout_sides", lambda *args: 0.3)
    results = verify_frozen_designs(folder, data.model.bundle_path)
    bad = results["original"]
    assert bad["status"] == "invalid" and not bad["valid"]
    assert bad["geometry_frames_checked"] == 121 and bad["physical_p_ratio"] is None
    assert bad["geometry_failures"] == [{"frame": 43, "reason": "crossing_or_overlap"}]
    assert np.isnan(np.load(bad["trajectory_path"])["p_ratio"]).all()
    assert results["optimized"]["valid"] and results["optimized"]["physical_p_ratio"] == 0.3
    status = json.loads((folder / "verification_status.json").read_text())
    assert status["completed"] == ["optimized"] and status["invalid"] == ["original"]


def test_audit_uses_each_periodic_box_and_records_all_failures():
    import numpy as np
    from graph_utils.box import Box
    from lss.engineering.evaluation import _audit_reid_geometry

    graph = SimpleNamespace(x=torch.tensor([[9., 3.], [1., 3.], [0., 4.], [0., 5.]]),
                            edge_index=torch.tensor([[0, 2], [1, 3]]), box=Box(0, 10, 0, 10, -1, 1))
    xy = np.repeat(graph.x.numpy()[None], 5, axis=0)
    xy[1, 2, 1] = 2
    xy[2, 3] = xy[2, 2]
    xy[3, 2, 0] = np.nan
    bounds = np.repeat(np.array([[[0., 10.], [0., 10.]]]), 5, axis=0)
    bounds[4, 0, 1] = 20.
    audit = _audit_reid_geometry(graph, xy, bounds)
    assert audit["geometry_frames_checked"] == 5
    assert audit["geometry_bad_frames"] == 4
    assert audit["contact_pairs_by_frame"] == [0, 1, 0, 0, 0]
    assert [r["reason"] for r in audit["geometry_failures"]] == [
        "crossing_or_overlap", "collapsed_spring", "invalid_coordinates_or_box", "periodic_winding"]
