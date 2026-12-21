"""Recorded stage artifacts, checked against the reference pixel ordering."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .runner import sha256


REQUIRED = (('pca', 'features'), ('hdb', 'labels'), ('hdb', 'tiles'),
            ('rare', 'labels'), ('rare', 'tiles'), ('knn', 'labels'), ('dn', 'cube'))


class Artifacts:
    def __init__(self, cfg):
        self.cfg = cfg
        self.record_path = Path(cfg['paths']['run_record'])
        self.record = json.loads(self.record_path.read_text())
        if self.record['status'] != 'ok':
            raise ValueError('reference run did not finish successfully')

    def path(self, node, port):
        info = self.record['nodes'][node]
        p = Path(self.cfg['paths']['karak_root']) / info['outputs'][port]['file']
        if not p.is_file():
            raise FileNotFoundError(f'missing {node}.{port}; regenerate producing stage: {p}')
        if p.name != f'{info["recipe"]}__{port}.h5':
            raise ValueError(f'artifact filename disagrees with recipe: {p}')
        return p

    def load(self, node, port):
        from karak.stages.payloads import payload_from_h5
        with h5py.File(self.path(node, port)) as f:
            return payload_from_h5(f['payload'])

    def validate(self, node, port):
        path = self.path(node, port)
        with h5py.File(path) as f, h5py.File(self.cfg['paths']['h5']) as reference:
            group = f['payload']
            indices = reference['clusters/mineral_indices']
            if 'mineral_indices' in group:
                observed = group['mineral_indices']
                if observed.shape != indices.shape:
                    raise ValueError(f'{node}.{port}: pixel-index shape mismatch')
                for start in range(0, len(indices), 500_000):
                    if not np.array_equal(observed[start:start+500_000], indices[start:start+500_000]):
                        raise ValueError(f'{node}.{port}: coordinate ordering mismatch')
            if 'image_shape' in group.attrs:
                if tuple(group.attrs['image_shape']) != reference['masks/mineral'].shape:
                    raise ValueError(f'{node}.{port}: image geometry mismatch')
            upstream = json.loads(group.attrs.get('upstream', '{}'))
            flow = json.loads((self.record_path.parent / self.record['flow']['file']).read_text())
            # Verify recorded lineage where the serializer supplies it.
            for edge in flow['edges']:
                if edge['to']['node'] == node:
                    key = edge['to']['port']
                    expected = self.record['nodes'][edge['from']['node']]['recipe']
                    if key in upstream and upstream[key] != expected:
                        raise ValueError(f'{node}.{port}: upstream recipe mismatch for {key}')
            return {'node': node, 'port': port, 'path': str(path),
                    'sha256': sha256(path), 'bytes': path.stat().st_size,
                    'recipe': self.record['nodes'][node]['recipe'],
                    'upstream': upstream, 'coordinate_check': 'passed' if 'mineral_indices' in group else 'not_stored'}
