"""Explicit experiment runs with immutable configuration and failure records."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import platform
import subprocess
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    if cfg.get('schema_version') != 1:
        raise ValueError('unsupported experiment configuration version')
    for key, value in cfg['paths'].items():
        cfg['paths'][key] = str((path.parent / value).resolve())
    cfg['config_path'] = str(path)
    cfg['config_sha256'] = sha256(path)
    return cfg


def environment():
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    dist = importlib.metadata.distribution('karak')
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'analysis_commit': git('rev-parse', 'HEAD'),
            'analysis_dirty': bool(git('status', '--porcelain')),
            'source_sha256': {str(p.relative_to(root)): sha256(p) for p in sorted((root/'src').rglob('*.py'))},
            'karak_source': json.loads(dist.read_text('direct_url.json') or '{}'),
            'libraries': {n: importlib.metadata.version(n) for n in
                          ('numpy', 'scipy', 'scikit-learn', 'hdbscan', 'h5py', 'karak')},
            'uv_lock_sha256': sha256(root / 'uv.lock')}


def execute(args):
    cfg = load_config(args.config)
    if getattr(args, 'method', None):
        cfg['method'] = args.method
    now = datetime.now(timezone.utc)
    run_id = now.strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    out = Path(cfg['paths']['output']) / args.experiment / run_id
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'schema_version': 1, 'experiment': args.experiment, 'run_id': run_id,
                'status': 'running', 'started': now.isoformat(), 'config': cfg,
                'environment': environment()}
    write_json(out / 'manifest.json', manifest)
    print(f'experiment {args.experiment}: {out}', flush=True)
    try:
        revision = manifest['environment']['karak_source'].get('vcs_info', {}).get('commit_id')
        if revision != cfg['karak_revision']:
            raise ValueError(f'karak revision {revision} differs from configured {cfg["karak_revision"]}')
        module = importlib.import_module(f'.{args.experiment}', __package__)
        result = module.run(cfg, out)
        write_json(out / 'metrics.json', result)
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        (out / 'run.log').write_text(traceback.format_exc())
        raise
    finally:
        manifest['finished'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'manifest.json', manifest)
    write_json(out / 'complete.json', {'manifest_sha256': sha256(out / 'manifest.json')})
    print(f'experiment {args.experiment}: complete', flush=True)
    return 0
