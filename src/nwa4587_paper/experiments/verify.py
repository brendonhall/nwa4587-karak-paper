"""Cold run of the reference flow, with no reuse of historical stage outputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from ..io import Run
from .runner import sha256,write_json


def run(cfg,out):
    with Run.open(cfg['paths']['h5']) as reference:
        flow=reference.flow
    write_json(out/'flow.json',flow)
    work=out/'work'
    if work.exists(): raise ValueError('cold-run work directory must not exist')
    command=[shutil.which('karak'),'run',str(out/'flow.json'),'--input',cfg['paths']['eds'],
             '--out',str(out/'cold'),'--work',str(work),'--no-qc','--workers','4','--plain']
    # Empty cache permits spill/intermediate exports but cannot provide a hit.
    env={**os.environ,**{k:'4' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}}
    write_json(out/'command.json',command)
    print('verify: starting cold reference flow; output in cold.log',flush=True)
    with (out/'cold.log').open('w') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    record=json.loads((out/'cold/runs/latest/run.json').read_text())
    cached=[n for n,v in record['nodes'].items() if v['status']=='cached']
    if cached: raise ValueError(f'cold run unexpectedly reused cache: {cached}')
    fresh_h5=out/'cold.h5';rows=[]
    with Run.open(cfg['paths']['h5']) as old,Run.open(fresh_h5) as fresh:
        if old.labels.shape!=fresh.labels.shape: raise ValueError('fresh-run geometry changed')
        agreement=np.zeros(old.labels.shape,dtype=bool)
        both=old.mask&fresh.mask
        for key in sorted(set(old.keys.values())|set(fresh.keys.values())):
            a=old.labels==old.phase(key) if old.has(key) else np.zeros(old.labels.shape,bool)
            b=fresh.labels==fresh.phase(key) if fresh.has(key) else np.zeros(fresh.labels.shape,bool)
            intersection=int((a&b).sum());agreement|=a&b
            rows.append({'class':key,'reference_pixels':int(a.sum()),'fresh_pixels':int(b.sum()),
                         'intersection':intersection,'reference_retention':intersection/int(a.sum()) if a.any() else None,
                         'reference_pct':100*int(a.sum())/int(old.mask.sum()),
                         'fresh_pct':100*int(b.sum())/int(fresh.mask.sum())})
        result={'fresh_h5':str(fresh_h5),'fresh_sha256':sha256(fresh_h5),'reference_sha256':sha256(cfg['paths']['h5']),
                'cache_hits':cached,'common_pixels':int(both.sum()),
                'class_agreement_common':int((agreement&both).sum())/int(both.sum()),
                'classes':rows,'interpretation':'One cold-run verification, not a statistical repeatability study.',
                'scientific_review_pending':True}
    write_json(out/'verification.json',result)
    from . import tima
    comparison_out=out/'tima';comparison_out.mkdir()
    updated={**cfg,'paths':{**cfg['paths'],'h5':str(fresh_h5)}}
    result['fresh_tima']=tima.run(updated,comparison_out)
    return result
