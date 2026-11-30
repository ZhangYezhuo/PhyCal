import numpy as np
import pytest
import torch
from scipy.special import softmax

from cpamc.rank_calibration import HEADS, rank_features, true_ranks, rank_to_class, ordinal_loss, train_rank, view_slots
from cpamc.rank_cdf_calibration import calibration_ids, event_records
from cpamc.adapted_scoring import SCORERS, calibrate
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.utils import atomic_json, atomic_npz, read_json
from scripts.evaluate_adapted_scoring import reference_records


def test_rank_features_are_label_index_equivariant():
    rng=np.random.default_rng(3);z=rng.normal(size=(20,3));s=scores_from_logits(z)
    x=rng.normal(size=(20,24));y=rng.integers(0,3,20);perm=np.array([2,0,1])
    reordered=np.concatenate([x[:,:3][:,perm],x[:,3:6][:,perm],x[:,6:9][:,perm],x[:,9:]],axis=1)
    np.testing.assert_array_equal(rank_features(x,s),rank_features(reordered,s[:,perm]))
    np.testing.assert_array_equal(true_ranks(s,y),true_ranks(s[:,perm],np.argsort(perm)[y]))
    assert rank_features(x,s).shape==(20,27)


def test_rps_detects_batch_cancellation_and_merges_score_ties():
    z=torch.tensor(np.log([[.1,.9],[.9,.1]]),requires_grad=True)
    scores=torch.tensor([[0.,1.],[0.,1.]],dtype=torch.float64);ranks=torch.tensor([0,1])
    loss=ordinal_loss(z,scores,ranks)
    assert np.isclose(float(loss.detach()),.81)
    assert np.isclose(float((z.softmax(1)[:,0].mean()-.5).square().detach()),0)
    loss.backward();assert torch.isfinite(z.grad).all()
    tied=torch.tensor([[1.,1.,2.]],dtype=torch.float64)
    a=ordinal_loss(torch.tensor([[0.,0.,0.]]),tied,torch.tensor([0]))
    b=ordinal_loss(torch.tensor([[0.,0.,0.]]),tied,torch.tensor([1]))
    assert a==b


def test_rank_mapping_preserves_monotone_CDF_and_true_labels():
    rng=np.random.default_rng(4);s=rng.normal(size=(20,3));q=softmax(rng.normal(size=(20,3)),axis=1)
    mapped=rank_to_class(q,s);order=np.argsort(s,axis=1,kind='stable')
    np.testing.assert_array_equal(np.take_along_axis(mapped,order,axis=1),q)
    grid=np.sort(s.ravel());cdf=np.array([(mapped*(s<=t)).sum()/len(s) for t in grid])
    assert (np.diff(cdf)>=-1e-12).all() and np.isclose(cdf[-1],1)
    y=rng.integers(0,3,20);r=true_ranks(s,y)
    np.testing.assert_array_equal(rank_to_class(np.eye(3)[r],s),np.eye(3)[y])
    with pytest.raises(ValueError):
        rank_to_class(np.ones_like(q),s)


def test_Cp_internal_split_preserves_original_roles():
    role=dict(cp=np.arange(100,120),train=np.arange(50),validation=np.arange(50,100))
    cfg=dict(calibration_fit_samples=15,calibration_split_seed=42)
    split=calibration_ids(role,cfg,0,'low')
    np.testing.assert_array_equal(np.sort(np.r_[split['fit_ids'],split['validation_ids']]),role['cp'])
    assert not np.intersect1d(split['fit_ids'],split['validation_ids']).size
    np.testing.assert_array_equal(split['fit_ids'],calibration_ids(role,cfg,0,'low')['fit_ids'])
    bad=dict(role,cp=np.arange(90,110))
    with pytest.raises(AssertionError):
        calibration_ids(bad,cfg,0,'low')


def toy_training():
    torch.set_num_threads(1);rng=np.random.default_rng(7)
    fx=rng.normal(size=(6,16,27)).astype(np.float32);vx=rng.normal(size=(6,8,27)).astype(np.float32)
    fz=rng.normal(size=(6,16,3));vz=rng.normal(size=(6,8,3))
    fs=np.stack([scores_from_logits(z) for z in fz]);vs=np.stack([scores_from_logits(z) for z in vz])
    fy=rng.integers(0,3,16);vy=rng.integers(0,3,8)
    fr=np.stack([true_ranks(s,fy) for s in fs]);vr=np.stack([true_ranks(s,vy) for s in vs])
    ax=rng.normal(size=(32,27)).astype(np.float32);az=rng.normal(size=(32,3))
    cfg=dict(device='cpu',head_epochs=3,warmup_epochs=1,head_batch=8,content_hidden=8,quality_hidden=4,domain_hidden=8,
        head_learning_rate=.001,domain_learning_rate=.001,head_weight_decay=.0001,domain_weight=.1,grl_gamma=10,rank_nll_weight=.01)
    return (fx,fs,fr,fz,vx,vs,vr,ax,az),cfg


def weights(path):
    return torch.load(path,map_location='cpu',weights_only=False)['model']


def test_source_training_ignores_A_values(tmp_path):
    data,cfg=toy_training();a=list(data);a[-2]=a[-2]*100;a[-1]=-a[-1]*20
    p=train_rank(*data,cfg,tmp_path/'one','id',42,'rank_rps_source')
    q=train_rank(*a,cfg,tmp_path/'two','id',42,'rank_rps_source')
    for k,v in weights(p).items():
        assert torch.equal(v,weights(q)[k])
    record=read_json(p.parent/'training.json')
    assert not record['target_A_inputs_used'] and record['selected_epoch']>cfg['warmup_epochs']


def test_rank_training_resumes_exactly(tmp_path,monkeypatch):
    import cpamc.rank_calibration as module
    data,cfg=toy_training();expected=train_rank(*data,cfg,tmp_path/'full','id',42,'rank_rps_split')
    save=module.save_checkpoint
    def interrupt(path,payload):
        save(path,payload)
        if path.name=='last.pt':
            raise InterruptedError('test interruption after an atomic checkpoint')
    monkeypatch.setattr(module,'save_checkpoint',interrupt)
    with pytest.raises(InterruptedError):
        train_rank(*data,cfg,tmp_path/'resumed','id',42,'rank_rps_split')
    monkeypatch.setattr(module,'save_checkpoint',save)
    actual=train_rank(*data,cfg,tmp_path/'resumed','id',42,'rank_rps_split')
    for k,v in weights(expected).items():
        assert torch.equal(v,weights(actual)[k])
    assert read_json(expected.parent/'training.json')['history']==read_json(actual.parent/'training.json')['history']


def test_legacy_excludes_extra_views_but_matches_update_budget(tmp_path):
    data,cfg=toy_training();changed=[x.copy() for x in data]
    for x in changed[:7]:
        if x.dtype.kind=='f':
            x[4:]*=100
    p=train_rank(*data,cfg,tmp_path/'original','id',42,'rank_rps_split_legacy')
    q=train_rank(*changed,cfg,tmp_path/'changed','id',42,'rank_rps_split_legacy')
    for k,v in weights(p).items():
        assert torch.equal(v,weights(q)[k])
    r=read_json(p.parent/'training.json')
    assert r['allowed_view_indices']==[0,1,2,3] and all(x['source_updates']==12 for x in r['history'])
    assert len(view_slots(6,True,42))==len(view_slots(6,False,42))==6
    assert set(view_slots(6,True,42))=={0,1,2,3}


def test_synthetic_risk_evaluation(tmp_path,monkeypatch):
    import scripts.evaluate_rank_cdf_calibration as ev
    rng=np.random.default_rng(9);root=tmp_path/'run';parent=tmp_path/'parent';prepared=tmp_path/'prepared'
    directory=root/'seed_42/toy/low/high';old=parent/'seed_42/toy/low/high'
    ids=np.arange(1084);u=np.arange(1024);t=np.arange(1024,1084);cp=np.arange(1084,1104)
    labels=rng.integers(0,3,1104);allz=rng.normal(size=(len(SCORERS),len(ids),3));sz=rng.normal(size=(len(SCORERS),len(cp),3))
    z=allz[SCORERS.index('split_cdan')];student=allz[0];independent=rng.normal(size=z.shape);pseudo=rng.integers(0,3,len(ids))
    qr=softmax(rng.normal(size=(len(HEADS),len(ids),3)),axis=2);s=scores_from_logits(z)
    records=[];masks=[]
    for scorer,j in [('student',0),('split_cdan',SCORERS.index('split_cdan'))]:
        rr=calibrate(sz[j],labels[cp],allz[j,u],pseudo[u],independent[u],student[u],[.8,.9,.95])
        if scorer=='student':
            rr=[r for r in rr if r['method']=='sfcp_independent']
        records.extend(dict(scorer=scorer,**r) for r in rr)
        masks.extend(scores_from_logits(allz[j,t])<=decode_threshold(r) for r in rr)
    qs={h:rank_to_class(qr[j,u],s[u]) for j,h in enumerate(HEADS)}
    extra=event_records(s[u],qs,[.8,.9,.95]);records+=extra;masks.extend(s[t]<=decode_threshold(r) for r in extra)
    atomic_npz(directory/'predictions/100.npz',ids=ids,u=u,t=t,logits=z,student_logits=student,independent_logits=independent,
        sfcp_labels=pseudo,rank_posteriors=qr,packed_sets=np.packbits(np.stack(masks),axis=2))
    atomic_json(directory/'predictions/100.json',dict(records=records))
    atomic_npz(old/'predictions/100.npz',logits=allz)
    atomic_npz(old/'source_reference.npz',ids=cp,logits=sz)
    refs,refm=reference_records(allz,ids,u,t,labels[u],[64,1024],[.8,.9,.95],42)
    selected=[j for j,r in enumerate(refs) if r['scorer']=='split_cdan']
    atomic_npz(directory/'references/100.npz',ids=ids[t],packed_sets=np.packbits(refm[selected],axis=2))
    atomic_json(directory/'references/100.json',dict(records=[refs[j] for j in selected]))
    atomic_npz(prepared/'toy/metadata.npz',labels=labels,snrs=np.zeros(len(labels),np.int64))
    cfg=dict(datasets=['toy'],training_seeds=[42],sources=['low'],targets=['high'],seeds=[100],previous_root=str(parent),
        prepared_root=str(prepared),parent_root='unused',primary_method='rank_rps_split_soft')
    monkeypatch.setattr(ev,'verify_and_references',lambda root,cfg:None)
    monkeypatch.setattr(ev,'parent_evidence',lambda path:(dict(ids=ids,logits=student),{}))
    ev.evaluate(root,cfg)
    state=read_json(root/'state.json')
    assert state['status']=='complete' and state['unlabeled_working_points']==36 and state['reference_working_points']==6
    assert (root/'reports/tail_across_seeds.csv').exists() and (root/'reports/paired_primary.csv').exists()
