"""Disjoint comparison groups and count-based metrics (karak rows, TIMA columns)."""
import csv

import numpy as np


def load_groups(path, identities):
    rows = list(csv.DictReader(open(path)))
    result = {source: {} for source in identities}
    coarsening = {}
    for row in rows:
        source, key = row['source'], row['label_key']
        if source not in identities or key not in identities[source].values():
            raise ValueError(f'unknown identity: {source}/{key}')
        label = next(k for k,v in identities[source].items() if v == key)
        if label in result[source]:
            raise ValueError(f'duplicate identity: {source}/{key}')
        if row['disposition'] == 'include':
            a,b = row['split_group'], row['combined_group']
            if not a or not b:
                raise ValueError('included group must have split and combined identities')
            if a in coarsening and coarsening[a] != b:
                raise ValueError('combined groups are not a coarsening')
            coarsening[a] = b
        elif row['disposition'] != 'exclude' or not row['reason']:
            raise ValueError('invalid disposition or missing exclusion reason')
        result[source][label] = row
    for source in identities:
        if set(result[source]) != set(identities[source]):
            raise ValueError(f'incomplete correspondence for {source}')
    return result, coarsening


def remap(labels, mapping, groups):
    ids = {key:i for i,key in enumerate(groups)}
    result = np.full(labels.shape, -1, dtype=np.int16)
    for label,row in mapping.items():
        if row['disposition'] == 'include':
            result[labels == label] = ids[row['split_group']]
    unknown = set(int(x) for x in np.unique(labels)) - set(mapping)
    if unknown:
        raise ValueError(f'unmapped raster labels: {sorted(unknown)}')
    return result


def confusion(a,b,mask,n):
    if a.shape != b.shape or a.shape != mask.shape:
        raise ValueError('comparison shape mismatch')
    cm = np.zeros((n,n), dtype=np.int64)
    for start in range(0,a.shape[0],256):
        m=mask[start:start+256]
        x,y=a[start:start+256][m].astype(np.int64),b[start:start+256][m].astype(np.int64)
        if ((x<0)|(y<0)|(x>=n)|(y>=n)).any():
            raise ValueError('evaluation mask contains excluded labels')
        cm += np.bincount(x*n+y,minlength=n*n).reshape(n,n)
    return cm


def metrics(cm,groups):
    total=int(cm.sum())
    rows=[]
    for i,key in enumerate(groups):
        tp=int(cm[i,i]); predicted=int(cm[i].sum()); reference=int(cm[:,i].sum())
        rows.append({'group':key,'tp':tp,'fp':predicted-tp,'fn':reference-tp,
                     'karak_pixels':predicted,'tima_pixels':reference,
                     'precision':tp/predicted if predicted else None,
                     'recall':tp/reference if reference else None,
                     'f1':2*tp/(predicted+reference) if predicted+reference else None,
                     'karak_area_pct':100*predicted/total if total else None,
                     'tima_area_pct':100*reference/total if total else None,
                     'undefined_reason': 'absent_from_both' if not predicted+reference else
                         ('absent_from_karak' if not predicted else 'absent_from_tima' if not reference else None)})
    scores=[r['f1'] for r in rows if r['f1'] is not None]
    return {'n_included':total,'overall_concordance':int(np.trace(cm))/total if total else None,
            'macro_f1':sum(scores)/len(scores) if scores else None,'macro_n_groups':len(scores),
            'macro_convention':'all groups with support in either map; absent from both omitted',
            'per_group':rows,'confusion':cm.tolist(),'group_order':groups}


def coarsen(cm, groups, mapping):
    merged=sorted(set(mapping.values())); ids={key:i for i,key in enumerate(merged)}
    out=np.zeros((len(merged),len(merged)),dtype=np.int64)
    for i,a in enumerate(groups):
        for j,b in enumerate(groups):
            out[ids[mapping[a]],ids[mapping[b]]] += cm[i,j]
    return out,merged


def coverage(geometric, a, b, mappings):
    """Marginal exclusions and deterministic disjoint ledger; no label-dependent geometry."""
    retained=geometric.copy(); rows=[]
    for source,labels in (('karak',a),('tima',b)):
        reasons=sorted({r['reason'] for r in mappings[source].values() if r['disposition']=='exclude'})
        for reason in reasons:
            ids=[k for k,r in mappings[source].items() if r['disposition']=='exclude' and r['reason']==reason]
            excluded=np.isin(labels,ids)
            rows.append({'source':source,'reason':reason,'marginal_pixels':int((geometric&excluded).sum()),
                         'exclusive_pixels':int((retained&excluded).sum())})
            retained &= ~excluded
    assert sum(r['exclusive_pixels'] for r in rows)+int(retained.sum()) == int(geometric.sum())
    return retained,rows
