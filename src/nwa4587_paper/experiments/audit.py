"""Audit existing data and intermediate stages without rerunning clustering."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from ..io import Run
from .artifacts import Artifacts, REQUIRED
from .runner import sha256, write_json


def run(cfg, out):
    artifacts = Artifacts(cfg)
    inventory = []
    for node, port in REQUIRED:
        print(f'audit: validating {node}.{port}', flush=True)
        inventory.append(artifacts.validate(node, port))
    inputs = []
    for key in ('h5', 'tima', 'run_record'):
        p = Path(cfg['paths'][key])
        inputs.append({'role': key, 'path': str(p), 'sha256': sha256(p)})
    for p in sorted(Path(cfg['paths']['eds']).rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.png', '.csv'):
            inputs.append({'role': 'eds_or_mask', 'path': str(p), 'sha256': sha256(p)})
    rows = []
    with Run.open(cfg['paths']['h5']) as reference:
        expected_clean = reference.labels_before('oliv')[reference.mask]
        for node in ('hdb', 'rare', 'knn'):
            with h5py.File(artifacts.path(node, 'labels')) as f:
                labels = f['payload/labels'][:]
            ids, counts = np.unique(labels, return_counts=True)
            row = {'stage': node, 'n_pixels': len(labels),
                   'n_clusters': int((ids >= 0).sum()), 'noise': int((labels < 0).sum()),
                   'counts': {str(int(k)): int(v) for k,v in zip(ids,counts)}}
            rows.append(row)
            if node == 'knn' and not np.array_equal(labels, expected_clean):
                raise ValueError('recorded kNN labels disagree with reference before refinements')
        phase_evidence = [{'label': k, 'class': name, 'identification': 'requires author evidence review'}
                          for k,name in reference.keys.items()]
        metadata = {'shape_2x': reference.geometry.shape_2x, 'shape_1x': reference.geometry.shape_1x,
                    'factor': reference.geometry.factor, 'channels': reference.element_order,
                    'flow': reference.flow, 'refinements': reference.history}
    provenance = {'inputs': inputs, 'intermediates': inventory, 'geometry_and_flow': metadata,
                  'historical_karak': artifacts.record['karak'],
                  'limitations': ['Historical run records a dirty source tree; its commit alone is not a reproducible code snapshot.',
                                 'Intermediate files currently live in a local work cache and must be deposited or regenerated for release.',
                                 'Acquisition independence, interpretation history and mineral confidence require author evidence.']}
    write_json(out / 'provenance.json', provenance)
    write_json(out / 'phase_evidence.json', phase_evidence)
    write_json(out / 'stage_counts.json', rows)
    with (out / 'stages.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['stage','n_pixels','n_clusters','noise'])
        writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
    (out / 'missing_evidence.md').write_text('\n'.join('- '+s for s in provenance['limitations'])+'\n')
    return {'stages': rows, 'n_inputs': len(inputs), 'n_intermediates': len(inventory),
            'knn_matches_reference': True, 'scientific_review_pending': True}
