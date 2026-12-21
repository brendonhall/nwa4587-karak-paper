"""Descriptive check of existing map intensities; not quantitative EDS or validation.
Run from the analysis repository with uv run python experiments/submission/check_xenotime.py.
"""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.ndimage import binary_dilation
from nwa4587_paper.io import Run
from nwa4587_paper.experiments.runner import sha256

root=Path(__file__).resolve().parents[2]
out=root/'results/submission/xenotime-map-check'
out.mkdir(parents=True,exist_ok=True)
source=root/'results/paperflow.h5'
rows=[]
with Run.open(source) as r:
    mask=r.labels==r.phase('Xenotime')
    yy,xx=np.nonzero(mask)
    rs=slice(max(0,int(yy.min())-10),min(mask.shape[0],int(yy.max())+11))
    cs=slice(max(0,int(xx.min())-10),min(mask.shape[1],int(xx.max())+11))
    candidate=mask[rs,cs]
    ring=binary_dilation(candidate,iterations=5)&~candidate&r.mask[rs,cs]
    for element in ('Y','P','Ca','Si'):
        for processing in ('raw','denoised'):
            values=(r.node(f'raw/{element}')[rs,cs] if processing=='raw' else
                    r.node('denoised/cube')[rs,cs,r.element_order.index(element)])
            for region,m in (('candidate',candidate),('surrounding_5_pixel_ring',ring)):
                a=values[m].astype(float)
                rows.append(dict(element=element,processing=processing,region=region,n=len(a),
                                 mean=float(a.mean()),median=float(np.median(a)),
                                 q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75))))
with (out/'intensities.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'provenance.json').write_text(json.dumps(dict(source=str(source),sha256=sha256(source),
    script_sha256=sha256(__file__),roi=[rs.start,rs.stop,cs.start,cs.stop],
    interpretation='Stored map intensity units, not concentrations or spectra. Mask selected by the same chemistry; descriptive consistency only. Ring uses five iterations of 4-connected dilation at the stored 2x grid; no physical length assigned.'),indent=2)+'\n')
print(out)
for row in rows:
    if row['processing']=='raw':print(row)
