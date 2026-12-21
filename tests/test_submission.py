import csv
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from nwa4587_paper.io import Run
from nwa4587_paper.experiments.comparison import confusion, metrics, coarsen, coverage, load_groups
from nwa4587_paper.experiments.artifacts import Artifacts
from nwa4587_paper.experiments.runner import execute, environment


def test_metrics_and_coarsening():
    cm=np.array([[2,1,0],[3,4,0],[0,0,0]],dtype=np.int64)
    m=metrics(cm,['a','b','absent'])
    assert m['per_group'][0]['precision']==pytest.approx(2/3)
    assert m['per_group'][0]['recall']==pytest.approx(2/5)
    assert m['per_group'][2]['f1'] is None
    assert m['macro_n_groups']==2
    merged,names=coarsen(cm,['a','b','absent'],{'a':'same','b':'same','absent':'absent'})
    assert merged.sum()==cm.sum()
    assert metrics(merged,names)['overall_concordance']==1
    missed=metrics(np.array([[0,0],[5,0]]),['a','b'])
    assert missed['per_group'][0]['f1']==0
    assert missed['per_group'][0]['precision'] is None


def test_mask_and_exclusion_conservation():
    a=np.array([[0,1,-1],[1,0,0]]); b=np.array([[0,-1,1],[1,0,-1]])
    mapping={i:{'disposition':'exclude' if i==-1 else 'include','reason':'missing' if i==-1 else ''} for i in (-1,0,1)}
    mask,ledger=coverage(np.ones(a.shape,bool),a,b,{'karak':mapping,'tima':mapping})
    assert sum(r['exclusive_pixels'] for r in ledger)+mask.sum()==6
    assert confusion(a,b,mask,2).tolist()==[[2,0],[0,1]]
    with pytest.raises(ValueError,match='excluded'):
        confusion(a,b,np.ones(a.shape,bool),2)


def test_mapping_rejects_duplicate_and_missing(tmp_path):
    p=tmp_path/'groups.csv'
    p.write_text('source,label_key,split_group,combined_group,disposition,reason\nkarak,A,a,a,include,\nkarak,A,a,a,include,\n')
    with pytest.raises(ValueError,match='duplicate'):
        load_groups(p,{'karak':{0:'A'}})
    p.write_text('source,label_key,split_group,combined_group,disposition,reason\n')
    with pytest.raises(ValueError,match='incomplete'):
        load_groups(p,{'karak':{0:'A'}})


def test_lossless_labels_preserve_epoxy(synth_h5):
    with Run.open(synth_h5) as r:
        full=r.assemble_labels_1x(preserve_epoxy=True)
        old=r.labels_1x
        if r.has('Epoxy'):
            epoxy=full==r.phase('Epoxy')
            assert epoxy.any()
            assert (old[epoxy]==-1).all()
        assert full.shape==old.shape


def test_artifact_coordinate_mismatch(tmp_path):
    h5=tmp_path/'ref.h5'; artifact=tmp_path/'abc__labels.h5'
    with h5py.File(h5,'w') as f:
        f['clusters/mineral_indices']=np.array([[0,0],[0,1]])
        f['masks/mineral']=np.ones((1,2),bool)
    with h5py.File(artifact,'w') as f:
        f['payload/mineral_indices']=np.array([[0,1],[0,0]])
    record=tmp_path/'run.json'
    record.write_text(json.dumps({'status':'ok','nodes':{'hdb':{'recipe':'abc','outputs':{'labels':{'file':artifact.name}}}}}))
    adapter=Artifacts({'paths':{'run_record':str(record),'karak_root':str(tmp_path),'h5':str(h5)}})
    with pytest.raises(ValueError,match='ordering'):
        adapter.validate('hdb','labels')
    artifact.unlink()
    with pytest.raises(FileNotFoundError,match='regenerate'):
        adapter.path('hdb','labels')


def test_failed_run_has_no_completion_marker(tmp_path):
    cfg=tmp_path/'cfg.json'
    cfg.write_text(json.dumps({'schema_version':1,'paths':{'output':'out'},'karak_revision':'not-the-installed-version'}))
    with pytest.raises(ValueError,match='revision'):
        execute(SimpleNamespace(config=str(cfg),experiment='audit'))
    manifests=list((tmp_path/'out').rglob('manifest.json'))
    assert len(manifests)==1
    assert json.loads(manifests[0].read_text())['status']=='failed'
    assert not list((tmp_path/'out').rglob('complete.json'))


def test_matching_unmatched_and_permutation():
    from nwa4587_paper.experiments.matching import match
    a=np.eye(3);b=a[[2,0]]
    similarities,mapping=match(a,b,0.8)
    assert mapping=={0:1,2:0}
    assert similarities.shape==(3,2)
    _,none=match(a,np.ones((1,3)),0.9)
    assert none=={}


def test_stage_transition_conserves_counts():
    from nwa4587_paper.experiments.pass2 import transition_counts
    rows=transition_counts(np.array([-1,-1,0,1]),np.array([0,2,0,1]))
    assert sum(r['pixels'] for r in rows)==4
    assert {'before':-1,'after':2,'pixels':1} in rows
    with pytest.raises(ValueError,match='population'):
        transition_counts(np.array([1]),np.array([1,2]))


def test_decode_preserves_legacy_classes(synth_tima):
    from nwa4587_paper.tima_core import decode_tima
    from nwa4587_paper.experiments.tima import decode
    old=decode_tima(synth_tima);new=decode(synth_tima)
    assert np.array_equal(old,np.where(new<0,-1,new))


@pytest.mark.parametrize("method", ["kmeans_11", "global_sampled"])
def test_baseline_small_workflow(tmp_path,monkeypatch,method):
    from nwa4587_paper.experiments import baselines
    rng=np.random.default_rng(1)
    cube=rng.random((20,20,3)).astype(np.float32)
    coords=np.column_stack(np.unravel_index(np.arange(400),(20,20)))
    class FakeArtifacts:
        def __init__(self,cfg): pass
        def validate(self,n,p): return {'node':n,'port':p}
        def load(self,n,p):
            if n=='pca': return SimpleNamespace(features=cube.reshape(-1,3),mineral_indices=coords)
            if n=='hdb': return SimpleNamespace(labels=np.argmax(cube.reshape(-1,3),axis=1))
            return SimpleNamespace(pixels=cube)
    monkeypatch.setattr(baselines,'Artifacts',FakeArtifacts)
    cfg={'method':method,'baselines':{'seed':42,'sample_n':200,'cosine_threshold':0.8,
        'min_cluster_size':10,'min_samples':5,'knn_k':5}}
    result=baselines.run(cfg,tmp_path)
    assert result['fit_pixels']==200 and result['evaluation_pixels']==400
    json.dumps(result, allow_nan=False)
    assert np.load(tmp_path/'fit_indices.npy').shape==(200,)
    assert len(result['matches'])==3
    assert all(r['outside_reference_pixels']>=0 for r in result['matches'])
