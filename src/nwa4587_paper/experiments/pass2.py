"""Paired pass-2 ablation, preserving the recorded discovery population."""
import time

import numpy as np

from ..io import Run
from .artifacts import Artifacts
from .runner import write_json,sha256
from .tima import csv_write


def transition_counts(before,after):
    if before.shape != after.shape:
        raise ValueError('transition population mismatch')
    pairs,counts=np.unique(np.stack([before,after],axis=1),axis=0,return_counts=True)
    return [{'before':int(a),'after':int(b),'pixels':int(n)} for (a,b),n in zip(pairs,counts)]


def run(cfg,out):
    from karak.clustering.noise_assign import assign_noise_pixels
    artifacts=Artifacts(cfg)
    inputs=[artifacts.validate(n,p) for n,p in [('pca','features'),('hdb','labels'),('rare','labels'),('knn','labels')]]
    features=artifacts.load('pca','features')
    before=artifacts.load('hdb','labels').labels
    after=artifacts.load('rare','labels').labels
    recorded=artifacts.load('knn','labels').labels
    # No labels are allowed to move between unrelated pixel populations.
    if len(before)!=len(features.features) or after.shape!=before.shape or recorded.shape!=before.shape:
        raise ValueError('stage populations differ')
    params=artifacts.record['nodes']['knn']['params']
    print('pass2: computing C0 (pass 1 directly to kNN)',flush=True)
    started=time.monotonic()
    no_pass2=assign_noise_pixels(features.features,before,k=params['k'],device=params['device'])
    seconds=time.monotonic()-started
    np.save(out/'c0_labels.npy',no_pass2);np.save(out/'c1_labels.npy',recorded)
    transition=transition_counts(before,after)
    csv_write(out/'stage_transitions.csv',transition)
    class_rows=[]
    for label in sorted(int(x) for x in set(np.unique(no_pass2))|set(np.unique(recorded))):
        n0=int((no_pass2==label).sum());n1=int((recorded==label).sum())
        class_rows.append({'label':label,'c0_pixels':n0,'c1_pixels':n1,'delta_pp':100*(n1-n0)/len(before)})
    rare=[]
    with Run.open(cfg['paths']['h5']) as reference:
        for key in ('Xenotime','Zn-bearing Phase','Fe Oxyhydroxide'):
            anchor=reference.cleaned_labels_flat==reference.phase(key)
            # Use correspondence to the recorded post-kNN domain, never a hard-coded ID.
            vals,counts=np.unique(recorded[anchor],return_counts=True)
            label=int(vals[counts.argmax()])
            for name,labels in [('pass1',before),('pass2',after),('c0',no_pass2),('c1',recorded)]:
                assigned=labels==label
                rare.append({'class':key,'stage':name,'discovery_label':label,
                             'anchor_pixels':int(anchor.sum()),'anchor_retained':int((assigned&anchor).sum()),
                             'class_pixels':int(assigned.sum()),'outside_anchor':int((assigned&~anchor).sum())})
    csv_write(out/'rare_domains.csv',rare);csv_write(out/'class_changes.csv',class_rows)
    result={'input_artifacts':inputs,'c1_source':'recorded pinned-lineage output; not freshly recomputed',
            'n_pixels':len(before),'pass1_noise':int((before<0).sum()),'pass2_noise':int((after<0).sum()),
            'new_label_ids':sorted(int(i) for i in set(np.unique(after))-set(np.unique(before)) if i>=0),
            'changed_preexisting_assignments':int(((before>=0)&(before!=after)).sum()),
            'c0_c1_changed_pixels':int((no_pass2!=recorded).sum()),'c0_knn_seconds':seconds,
            'c0_sha256':sha256(out/'c0_labels.npy'),'c1_sha256':sha256(out/'c1_labels.npy'),
            'classes':class_rows,'rare_domain_diagnostics':rare,
            'interpretation':'Diagnostic correspondence to the reference map, not independent mineral accuracy.'}
    write_json(out/'pass2_effect.json',result)
    return result
