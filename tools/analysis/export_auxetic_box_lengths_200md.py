"""Read actual simulation-box lengths for notebook03's ten fixed examples."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'notebooks/results/narrative03_200md'
manifest_path=ROOT/'notebooks/results/mini_temperature200_frames500/data_manifest.json'
manifest=json.loads(manifest_path.read_text())
selected=pd.read_csv(OUT/'selection.csv')
rows=[];inputs=[]
for entry in selected.itertuples():
    record=manifest['datasets'][entry.source]['records'][int(entry.trajectory_id)]
    path=Path(record['trajectory_path'])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==record['trajectory_sha256']
    trajectory=torch.load(path,map_location='cpu',weights_only=False)
    assert int(trajectory[0].source_index)==int(entry.trajectory_id)
    for frame,graph in enumerate(trajectory[:200]):
        assert int(graph.time)==frame*200
        lx=float(graph.box.x2-graph.box.x1)
        ly=float(graph.box.y2-graph.box.y1)
        assert np.isfinite([lx,ly]).all() and min(lx,ly)>0
        rows.append(dict(source=entry.source,trajectory_id=int(entry.trajectory_id),
                         frame=frame,md_step=frame*200,Lx=lx,Ly=ly))
    inputs.append(dict(source=entry.source,trajectory_id=int(entry.trajectory_id),
                       path=str(path),sha256=digest))
result=pd.DataFrame(rows)
assert len(result)==2000 and result.groupby(['source','trajectory_id']).size().eq(200).all()
result.to_csv(OUT/'auxetic_box_lengths.csv',index=False)
(OUT/'auxetic_box_lengths_provenance.json').write_text(json.dumps(dict(
    definition='Actual stored simulation box: x2-x1 and y2-y1; not boundary-node widths or strain',
    frames=[0,199],cadence_MD=200,inputs=inputs,
    exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
print(result.groupby('source').agg(rows=('Ly','size'),min_Ly=('Ly','min'),max_Ly=('Ly','max')))
