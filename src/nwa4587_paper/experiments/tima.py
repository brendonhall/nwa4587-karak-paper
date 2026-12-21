"""Conservative grouped TIMA comparison with a fixed evaluation mask."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from .. import constants as C
from ..io import Run
from ..tima_core import read_rgb8, align
from .comparison import load_groups,remap,confusion,metrics,coarsen,coverage
from .runner import sha256,write_json


def decode(path):
    # Keep numerical classification semantics of the existing decoder, but use
    # bounded chunks and preserve the reasons it collapsed into -1.
    arr=read_rgb8(path)[:-C.TIMA_LEGEND_TRIM_ROWS]
    shape=arr.shape[:2]; flat=arr.reshape(-1,3)
    out=np.empty(len(flat),dtype=np.int16)
    palette=np.array([p.rgb for p in C.TIMA_PHASES],dtype=np.float32)
    for start in range(0,len(flat),250_000):
        rgb=flat[start:start+250_000].astype(np.float32)
        distances=((rgb[:,None,:]-palette[None,:,:])**2).sum(2)
        best=distances.argmin(1); d=distances[np.arange(len(rgb)),best]
        labels=best.astype(np.int16)
        labels[d>C.TIMA_COLOR_DISTANCE_MAX**2]=-2
        achromatic=((rgb.max(1)-rgb.min(1))<C.TIMA_ACHROMATIC_RANGE)&(rgb.max(1)>C.TIMA_ACHROMATIC_MIN)
        labels[achromatic]=-3
        out[start:start+len(rgb)]=labels
    return out.reshape(shape)


def csv_write(path,rows):
    if not rows: return
    with Path(path).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(cfg,out):
    mapping_path=Path(cfg['config_path']).parent/'comparison_groups.csv'
    with Run.open(cfg['paths']['h5']) as reference:
        identities={'karak':{**reference.keys,-1:'Unassigned'},
                    'tima':{**C.TIMA_NAMES,-2:'Decode distance rejection',-3:'Achromatic suppression'}}
        mappings,merging=load_groups(mapping_path,identities)
        groups=sorted(merging)
        karak=reference.assemble_labels_1x(preserve_epoxy=True)
        factor=reference.geometry.ratio
        valid=np.repeat(np.repeat(reference.node('masks/valid')[:],factor,0),factor,1)
        valid=valid[:karak.shape[0],:karak.shape[1]]
    print('tima: decoding colour export',flush=True)
    tima=decode(cfg['paths']['tima'])
    dx,dy=cfg['comparison']['dx'],cfg['comparison']['dy']
    a,b,alignment=align(karak,tima,dx,dy)
    x0,y0,x1,y1=alignment['karak_window_xyxy']
    geometric=valid[y0:y1,x0:x1]
    mask,ledger=coverage(geometric,a,b,mappings)
    ga,gb=remap(a,mappings['karak'],groups),remap(b,mappings['tima'],groups)
    cm=confusion(ga,gb,mask,len(groups)); combined,merged=coarsen(cm,groups,merging)
    mask_hash=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
    result={'status':'provisional_pending_author_mapping_and_landmark_review',
            'alignment':alignment,'comparison_groups_sha256':sha256(mapping_path),
            'input_sha256':{'karak':sha256(cfg['paths']['h5']),'tima':sha256(cfg['paths']['tima'])},
            'n_geometric':int(geometric.sum()),'coverage_fraction':int(mask.sum())/int(geometric.sum()),
            'evaluation_mask_sha256':mask_hash,'mask_shape':list(mask.shape),
            'geometry_note':'karak valid polygon upscaled nearest-neighbour, cropped to raster overlap; no separate TIMA specimen mask',
            'split':metrics(cm,groups),'combined':metrics(combined,merged),'exclusions':ledger}
    csv_write(out/'coverage.csv',ledger)
    csv_write(out/'per_group.csv',result['split']['per_group'])
    np.save(out/'confusion_split.npy',cm);np.save(out/'confusion_combined.npy',combined)
    # One physical population evaluable at all nine offsets, not nine varying masks.
    offsets=[(dx+i,dy+j) for j in (-1,0,1) for i in (-1,0,1)]
    h,w=karak.shape; ht,wt=tima.shape
    left=max(0,max(-x for x,y in offsets));top=max(0,max(-y for x,y in offsets))
    right=min(w,min(wt-x for x,y in offsets));bottom=min(h,min(ht-y for x,y in offsets))
    k=remap(karak[top:bottom,left:right],mappings['karak'],groups)
    fixed=valid[top:bottom,left:right].copy()&(k>=0)
    for x,y in offsets:
        t=remap(tima[top+y:bottom+y,left+x:right+x],mappings['tima'],groups)
        fixed &= t>=0
    sensitivity=[]
    for x,y in offsets:
        t=remap(tima[top+y:bottom+y,left+x:right+x],mappings['tima'],groups)
        c=confusion(k,t,fixed,len(groups));cc,gg=coarsen(c,groups,merging)
        sensitivity.append({'dx':x,'dy':y,'n_included':int(fixed.sum()),
                            'split':metrics(c,groups)['overall_concordance'],
                            'combined':metrics(cc,gg)['overall_concordance']})
    result['registration_sensitivity']=sensitivity
    result['landmark_status']='not independently verified; author/structural landmark review required'
    csv_write(out/'registration_sensitivity.csv',sensitivity)
    write_json(out/'comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,6))
    denom=cm.sum(1,keepdims=True)
    image=ax.imshow(np.divide(cm,denom,out=np.zeros_like(cm,dtype=float),where=denom>0),vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(len(groups)),groups,rotation=45,ha='right');ax.set_yticks(range(len(groups)),groups)
    ax.set(xlabel='TIMA comparison group',ylabel='karak comparison group',title='Row-normalized concordance on fixed evaluable mask')
    fig.colorbar(image,ax=ax,label='Fraction of karak group');fig.tight_layout();fig.savefig(out/'confusion.pdf');plt.close(fig)
    return result
