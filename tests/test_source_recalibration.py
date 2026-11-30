import numpy as np
import pytest
import torch
from scipy.special import softmax

from cpamc.source_recalibration import HEADS,MODELS,ROLE_NAMES,split_ids,calibration_records,train_calibrator
from cpamc.rank_calibration import true_ranks,rank_to_class,HEADS as OLD_HEADS
from cpamc.adapted_scoring import SCORERS,calibrate
from cpamc.rank_cdf_calibration import event_records
from cpamc.rank_residual_calibration import seal_context
from cpamc.unlabeled_cdf import SourceReference,scores_from_logits,cdf_mass
from cpamc.unlabeled_calibration import weighted_quantile
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.utils import atomic_json,atomic_npz,read_json,file_hash
from scripts.evaluate_adapted_scoring import reference_records


def test_four_roles_are_exhaustive_disjoint_and_order_invariant():
    cp=np.arange(100,1124);sizes=[512,128,192,192]
    split=split_ids(cp,sizes,42);again=split_ids(cp[::-1],sizes,42)
    assert set(split)==set(ROLE_NAMES) and [len(split[k]) for k in ROLE_NAMES]==sizes
    np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))),cp)
    for name in ROLE_NAMES:
        np.testing.assert_array_equal(split[name],again[name])
    with pytest.raises(ValueError):
        split_ids(np.r_[cp[:-1],cp[0]],sizes,42)
    with pytest.raises(ValueError):
        split_ids(cp,[512,128,192,191],42)


def test_residual_reproduces_calibration_CDF_but_raw_remains_weighted_quantile():
    rng=np.random.default_rng(3);s=scores_from_logits(rng.normal(size=(30,3)));y=rng.integers(0,3,len(s))
    q={name:softmax(rng.normal(size=s.shape),axis=1) for name in MODELS}
    ref=SourceReference(np.arange(len(s)),s,y,np.ones(len(s)))
    records,estimates=calibration_records(s,q,ref,q,[.8,.9,.95])
    assert len(records)==36
    for name,e in estimates.items():
        if name.endswith('_residual'):
            np.testing.assert_allclose(e['projected'],cdf_mass(s[np.arange(len(s)),y],np.ones(len(s)),e['grid'],len(s)),atol=1e-14)
    for rec in records:
        if rec['method'].endswith('_raw'):
            model=rec['method'].removesuffix('_raw')
            assert decode_threshold(rec)==weighted_quantile(s,q[model],min(1.,rec['nominal']*(1+1/len(s))))


def test_raw_ignores_source_labels_and_residual_uses_only_calibration_labels():
    s=np.tile([.1,5.],(20,1));q={name:np.full(s.shape,.5) for name in MODELS}
    refs=[SourceReference(np.arange(20),s,np.full(20,k),np.ones(20)) for k in (0,1)]
    first,_=calibration_records(s,q,refs[0],q,[.9]);second,_=calibration_records(s,q,refs[1],q,[.9])
    for a,b in zip(first,second):
        if a['method'].endswith('_raw'):
            assert a==b
        else:
            assert decode_threshold(a)==.1 and decode_threshold(b)==5.
    invalid=dict(q);invalid[MODELS[0]]=np.ones(s.shape)
    with pytest.raises(ValueError):
        calibration_records(s,invalid,refs[0],q,[.9])


def training_data():
    torch.set_num_threads(1);rng=np.random.default_rng(7)
    fx=rng.normal(size=(6,16,27)).astype(np.float32);vx=rng.normal(size=(6,8,27)).astype(np.float32)
    fz=rng.normal(size=(6,16,3));vz=rng.normal(size=(6,8,3))
    fs=np.stack([scores_from_logits(z) for z in fz]);vs=np.stack([scores_from_logits(z) for z in vz])
    fy=rng.integers(0,3,16);vy=rng.integers(0,3,8)
    fr=np.stack([true_ranks(s,fy) for s in fs]);vr=np.stack([true_ranks(s,vy) for s in vs])
    ax=rng.normal(size=(32,27)).astype(np.float32);az=rng.normal(size=(32,3))
    cfg=dict(device='cpu',head_epochs=6,minimum_epochs=4,budget_epoch=3,warmup_epochs=1,source_patience=2,source_min_delta=.00001,
        head_batch=8,content_hidden=8,quality_hidden=4,domain_hidden=8,head_learning_rate=.001,domain_learning_rate=.001,
        head_weight_decay=.0001,domain_weight=.1,grl_gamma=10,rank_nll_weight=.01)
    return (fx,fs,fr,fz,vx,vs,vr,ax,az),cfg


def weights(path):
    return torch.load(path,map_location='cpu',weights_only=False)['model']


def assert_weights_equal(a,b):
    for k,v in weights(a).items():
        assert torch.equal(v,weights(b)[k])


def test_source_only_training_is_invariant_to_A(tmp_path):
    data,cfg=training_data();changed=list(data);changed[-2]=changed[-2]*100;changed[-1]=-changed[-1]*20
    a=train_calibrator(*data,cfg,tmp_path/'one','id',42,'six_source')
    b=train_calibrator(*changed,cfg,tmp_path/'two','id',42,'six_source')
    for p,q in zip(a,b):
        assert_weights_equal(p,q)


def test_four_views_exclude_extra_support_and_keep_six_slots(tmp_path):
    data,cfg=training_data();changed=[x.copy() for x in data]
    for x in changed[:7]:
        if x.dtype.kind=='f':
            x[4:]*=100
    a=train_calibrator(*data,cfg,tmp_path/'one','id',42,'four_split')
    b=train_calibrator(*changed,cfg,tmp_path/'two','id',42,'four_split')
    for p,q in zip(a,b):
        assert_weights_equal(p,q)
    m=read_json(a[0].parent/'training.json')
    assert m['allowed_view_indices']==[0,1,2,3] and all(r['source_updates']==12 for r in m['history'])


def test_source_plateau_and_budget_checkpoint(tmp_path,monkeypatch):
    import cpamc.source_recalibration as module
    data,cfg=training_data();cfg['head_epochs']=8
    monkeypatch.setattr(module,'validation_metrics',lambda *a:dict(rps=.2,rank_nll=.5,clean_rps=.2,clean_rank_nll=.5))
    a,b=train_calibrator(*data,cfg,tmp_path,'id',42,'six_split')
    m=read_json(tmp_path/'training.json')
    assert m['epochs']==4 and m['stop_reason']=='source_validation_plateau'
    assert m['selected_epoch']==m['budget_selected_epoch']==2
    assert_weights_equal(a,b)


def test_improving_source_reaches_cap_with_distinct_budget_selection(tmp_path,monkeypatch):
    import cpamc.source_recalibration as module
    data,cfg=training_data();calls=[]
    def metrics(*args):
        calls.append(1);v=1/len(calls)
        return dict(rps=v,rank_nll=v,clean_rps=v,clean_rank_nll=v)
    monkeypatch.setattr(module,'validation_metrics',metrics)
    train_calibrator(*data,cfg,tmp_path,'id',42,'six_source')
    m=read_json(tmp_path/'training.json')
    assert m['epochs']==6 and m['stop_reason']=='epoch_cap'
    assert m['selected_epoch']==6 and m['budget_selected_epoch']==3


def test_early_stopping_resume_is_exact_including_budget_checkpoint(tmp_path,monkeypatch):
    import cpamc.source_recalibration as module
    data,cfg=training_data();expected=train_calibrator(*data,cfg,tmp_path/'full','id',42,'six_split')
    save=module.save_checkpoint
    def interrupt(path,payload):
        save(path,payload)
        if path.name=='last.pt' and payload['epoch']==3:
            raise InterruptedError('After atomic budget and last checkpoints')
    monkeypatch.setattr(module,'save_checkpoint',interrupt)
    with pytest.raises(InterruptedError):
        train_calibrator(*data,cfg,tmp_path/'resumed','id',42,'six_split')
    monkeypatch.setattr(module,'save_checkpoint',save)
    actual=train_calibrator(*data,cfg,tmp_path/'resumed','id',42,'six_split')
    for a,b in zip(expected,actual):
        assert_weights_equal(a,b)
    assert read_json(expected[0].parent/'training.json')['history']==read_json(actual[0].parent/'training.json')['history']


def test_synthetic_seal_replay_source_audit_and_target_evaluation(tmp_path,monkeypatch):
    import scripts.evaluate_rank_residual_calibration as ev
    rng=np.random.default_rng(9);root=tmp_path/'run';parent=tmp_path/'parent';comparison=tmp_path/'comparison';prepared=tmp_path/'prepared'
    directory=root/'seed_42/toy/low/high';old=parent/directory.relative_to(root);v7=comparison/directory.relative_to(root)
    ids=np.arange(1084);u=np.arange(1024);t=np.arange(1024,1084);cp=np.arange(1084,1116)
    y=rng.integers(0,3,1116);z=rng.normal(size=(len(ids),3));student=rng.normal(size=z.shape);independent=rng.normal(size=z.shape)
    pseudo=rng.integers(0,3,len(ids));qr=softmax(rng.normal(size=(len(OLD_HEADS),len(ids),3)),axis=2)
    cz=rng.normal(size=(6,len(cp),3));cs=np.stack([scores_from_logits(v) for v in cz]);cr=np.stack([true_ranks(s,y[cp]) for s in cs])
    cx=rng.normal(size=(6,len(cp),27)).astype(np.float32);tx=rng.normal(size=(len(ids),27)).astype(np.float32)
    split=split_ids(cp,[8,8,8,8],42);atomic_npz(directory.parent/'source_ids.npz',**split)
    data=dict(ids=cp,features=cx,scores=cs,logits=cz)
    atomic_npz(old/'source_rank_data.npz',**data,ranks=cr)
    allz=rng.normal(size=(len(SCORERS),len(ids),3));allz[0]=student;allz[SCORERS.index('split_cdan')]=z
    sz=rng.normal(size=(len(SCORERS),len(cp),3));sz[SCORERS.index('split_cdan')]=cz[0]
    atomic_npz(v7/'source_reference.npz',ids=cp,logits=sz);atomic_npz(v7/'predictions/100.npz',logits=allz)
    records=[];masks=[]
    for scorer,j in [('student',0),('split_cdan',SCORERS.index('split_cdan'))]:
        rr=calibrate(sz[j],y[cp],allz[j,u],pseudo[u],independent[u],student[u],[.8,.9,.95])
        if scorer=='student':
            rr=[r for r in rr if r['method']=='sfcp_independent']
        records.extend(dict(scorer=scorer,**r) for r in rr);masks.extend(scores_from_logits(allz[j,t])<=decode_threshold(r) for r in rr)
    s=scores_from_logits(z);extra=event_records(s[u],{h:rank_to_class(qr[j,u],s[u]) for j,h in enumerate(OLD_HEADS)},[.8,.9,.95])
    records+=extra;masks.extend(s[t]<=decode_threshold(r) for r in extra)
    atomic_npz(old/'predictions/100.npz',ids=ids,u=u,t=t,logits=z,student_logits=student,independent_logits=independent,
        sfcp_labels=pseudo,rank_posteriors=qr,packed_sets=np.packbits(np.stack(masks),axis=2))
    atomic_json(old/'predictions/100.json',dict(records=records))
    oldfiles=[old/'source_rank_data.npz',old/'predictions/100.npz',old/'predictions/100.json']
    atomic_json(old/'sealed.json',dict(hashes={str(p.relative_to(old)):file_hash(p) for p in oldfiles}))
    _,cfg=training_data();cfg.update(datasets=['toy'],training_seeds=[42],sources=['low'],targets=['high'],seeds=[100],
        previous_root=str(parent),comparison_root=str(comparison),prepared_root=str(prepared),parent_root='unused',
        source_role_sizes=[8,8,8,8],primary_method='six_split_residual',noise_powers=[0.,.1,.316227766,1.,2.,4.],coverages=[.8,.9,.95])
    checkpoints={};fit=np.searchsorted(cp,split['fit_ids']);val=np.searchsorted(cp,split['selection_ids'])
    for h in HEADS:
        final,budget=train_calibrator(cx[:,fit],cs[:,fit],cr[:,fit],cz[:,fit],cx[:,val],cs[:,val],cr[:,val],tx[:32],z[:32],
            cfg,directory/'heads'/h,'id',42,h)
        checkpoints[h+'_30']=budget;checkpoints[h]=final
    seal_context(directory,old,data,dict(ids=ids,features=tx,logits=z),split,checkpoints,{100:dict(ids=ids,u=u,t=t)},cfg,'id',{})
    atomic_json(root/'protocol.json',dict(identity='id',implementation={},config=cfg))
    atomic_json(root/'predictions_sealed.json',dict(identity='id',hashes={str((directory/'sealed.json').relative_to(root)):file_hash(directory/'sealed.json')}))
    ev.verify_predictions(root,cfg)
    assert read_json(root/'validation.json')['prediction_and_threshold_replays']==72
    refs,refm=reference_records(allz,ids,u,t,y[u],[64,1024],[.8,.9,.95],42);chosen=[j for j,r in enumerate(refs) if r['scorer']=='split_cdan']
    refpath=old/'references/100.npz'
    atomic_npz(refpath,ids=ids[t],packed_sets=np.packbits(refm[chosen],axis=2));atomic_json(refpath.with_suffix('.json'),dict(records=[refs[j] for j in chosen]))
    atomic_json(parent/'references_sealed.json',dict(hashes={str(p.relative_to(parent)):file_hash(p) for p in (refpath,refpath.with_suffix('.json'))}))
    atomic_npz(prepared/'toy/metadata.npz',labels=y,snrs=np.zeros(len(y),np.int64))
    monkeypatch.setattr(ev,'parent_evidence',lambda path:(dict(ids=ids,logits=student),{}))
    ev.evaluate(root,cfg)
    state=read_json(root/'state.json')
    assert state['status']=='complete' and state['unlabeled_working_points']==72 and state['reference_working_points']==6
    assert state['source_audit_working_points']==234
    assert (root/'reports/source_audit_across_seeds.csv').exists() and (root/'reports/paired_primary.csv').exists()
