"""Fixed practical-workflow baselines; no expert refinement in either arm."""
import os
import resource
import subprocess
import sys
import time

import numpy as np

from .artifacts import Artifacts
from .matching import fingerprints,match
from .runner import sha256,write_json
from .tima import csv_write

METHODS=('kmeans_11','kmeans_16','gmm_11','gmm_16','global_sampled')


def run(cfg,out):
    method=cfg.get('method')
    if method is None:
        rows=[]
        for name in METHODS:
            env={**os.environ,**{k:'4' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}}
            command=[sys.executable,'-m','nwa4587_paper.cli','experiment','baselines','--config',cfg['config_path'],'--method',name]
            with (out/f'{name}.log').open('w') as log:
                print(f'baselines: starting {name}',flush=True)
                rc=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            rows.append({'method':name,'returncode':rc,'log':f'{name}.log'})
        write_json(out/'conditions.json',rows)
        if any(row['returncode'] for row in rows):
            raise RuntimeError('one or more baseline conditions failed; see condition logs')
        return {'conditions':rows,'comparison':'practical workflows, not a controlled same-sample attribution to tiling'}
    if method not in METHODS: raise ValueError(f'unknown baseline {method}')
    artifacts=Artifacts(cfg);params=cfg['baselines']
    inputs=[artifacts.validate(n,p) for n,p in [('pca','features'),('hdb','labels'),('dn','cube')]]
    start=time.monotonic()
    features=artifacts.load('pca','features')
    x=features.features;coords=features.mineral_indices
    ref=artifacts.load('hdb','labels').labels
    idx=np.random.default_rng(params['seed']).choice(len(x),size=min(len(x),params['sample_n']),replace=False)
    np.save(out/'fit_indices.npy',idx)
    load_seconds=time.monotonic()-start
    if method.startswith('kmeans'):
        from sklearn.cluster import KMeans
        model=KMeans(n_clusters=int(method.split('_')[1]),n_init=4,max_iter=300,tol=1e-4,random_state=params['seed'])
    elif method.startswith('gmm'):
        from sklearn.mixture import GaussianMixture
        model=GaussianMixture(n_components=int(method.split('_')[1]),covariance_type='full',n_init=1,max_iter=100,tol=1e-3,reg_covar=1e-6,random_state=params['seed'])
    else:
        import hdbscan
        model=hdbscan.HDBSCAN(min_cluster_size=params['min_cluster_size'],min_samples=params['min_samples'],prediction_data=True,core_dist_n_jobs=4)
    print(f'{method}: fitting {len(idx)} of {len(x)} pixels',flush=True)
    start=time.monotonic();model.fit(x[idx]);fit_seconds=time.monotonic()-start
    model_params={k: ({'location': v.location, 'type': 'joblib.Memory'} if k == 'memory' and hasattr(v, 'location') else v)
                  for k,v in model.get_params().items()}
    model_params={k: str(v) if isinstance(v,float) and not np.isfinite(v) else v
                  for k,v in model_params.items()}
    converged=bool(model.converged_) if hasattr(model,'converged_') else None
    iterations=int(model.n_iter_) if hasattr(model,'n_iter_') else None
    labels=np.empty(len(x),dtype=np.int32)
    start=time.monotonic()
    for lo in range(0,len(x),100_000):
        if method=='global_sampled':
            import hdbscan
            labels[lo:lo+100_000]=hdbscan.approximate_predict(model,x[lo:lo+100_000])[0]
        else: labels[lo:lo+100_000]=model.predict(x[lo:lo+100_000])
    predict_seconds=time.monotonic()-start
    np.save(out/'raw_labels.npy',labels)
    reassignment_seconds=0.0
    if (labels<0).any() and (labels>=0).any():
        from karak.clustering.noise_assign import assign_noise_pixels
        start=time.monotonic();clean=assign_noise_pixels(x,labels,k=params['knn_k'],device='cpu')
        reassignment_seconds=time.monotonic()-start;np.save(out/'knn_labels.npy',clean);del clean
    del model,x,features
    cube=artifacts.load('dn','cube').pixels
    ref_ids,ref_fp,ref_counts=fingerprints(cube,coords,ref)
    ids,fp,counts=fingerprints(cube,coords,labels)
    similarities,matches=match(ref_fp,fp,params['cosine_threshold'])
    np.save(out/'cosine_matrix.npy',similarities)
    rows=[];overlaps=np.zeros((len(ref_ids),len(ids)),dtype=np.int64)
    for i,r in enumerate(ref_ids):
        vals,ns=np.unique(labels[ref==r],return_counts=True)
        counts_dict=dict(zip(vals,ns))
        for j,l in enumerate(ids): overlaps[i,j]=counts_dict.get(l,0)
        j=matches.get(i)
        overlap=int(overlaps[i,j]) if j is not None else 0
        rows.append({'reference_label':int(r),'baseline_label':int(ids[j]) if j is not None else None,
                     'cosine':float(similarities[i,j]) if j is not None else None,
                     'reference_pixels':int(ref_counts[i]),'baseline_pixels':int(counts[j]) if j is not None else 0,
                     'intersection_pixels':overlap,'reference_retention':overlap/int(ref_counts[i]),
                     'outside_reference_pixels':int(counts[j])-overlap if j is not None else 0})
    np.save(out/'overlap_matrix.npy',overlaps);csv_write(out/'cluster_matches.csv',rows)
    return {'method':method,'input_artifacts':inputs,'seed':params['seed'],'fit_indices_sha256':sha256(out/'fit_indices.npy'),
            'model_params':model_params,'converged':converged,'iterations':iterations,
            'thread_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            'knn_parallelism':'pinned karak CPU kNN uses n_jobs=-1',
            'fit_pixels':len(idx),'evaluation_pixels':len(labels),'n_clusters':len(ids),
            'noise_pixels':int((labels<0).sum()),'load_seconds':load_seconds,'fit_seconds':fit_seconds,
            'predict_seconds':predict_seconds,'reassignment_seconds':reassignment_seconds,
            'peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            'memory_scope':'whole worker including loading and correspondence computation',
            'reference':'raw pass-1 domains; noise excluded from reference-domain denominators',
            'threshold':params['cosine_threshold'],'matches':rows,
            'unmatched_baseline_labels':[int(ids[j]) for j in range(len(ids)) if j not in matches.values()],
            'interpretation':'correspondence to discovered reference domains, not independent accuracy; full tiled and sampled baseline fit populations differ'}
