import numpy as np
import pytest
import torch
from scipy.special import softmax

from cpamc.adapted_scoring import SCORERS, CALIBRATORS, calibrate, adapter_logits, source_evidence
from cpamc.quality_adaptation import QualityTeacher, predict_adapter, HEADS
from cpamc.noise_calibration import teacher_features
from cpamc.cdan_sfcp import calibrate as old_calibrate
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.utils import atomic_npz, atomic_json, file_hash, read_json
from scripts.evaluate_adapted_scoring import reference_records


def test_student_calibration_reproduces_old_thresholds():
    rng = np.random.default_rng(3); sz = rng.normal(size=(80, 3)); uz = rng.normal(size=(128, 3))
    sy = rng.integers(0, 3, 80); pseudo = rng.integers(0, 3, 128)
    evidence = {k:pseudo for k in ('sfcp_shared_features', 'sfcp_independent', 'independent_argmax')}
    old, _ = old_calibrate(np.arange(80), sz, sy, np.ones(80), uz, evidence, [.8,.9,.95])
    new = calibrate(sz, sy, uz, pseudo, uz*.3, uz, [.8,.9,.95])
    assert len(new) == 18 and set(r['method'] for r in new) == set(CALIBRATORS)
    aliases = dict(source_lac='source_lac', sfcp_independent='sfcp_independent', cdan_soft='raw_soft',
                   self_soft='raw_soft', self_hard='hard_pseudo')
    for r in new:
        if r['method'] in aliases:
            before = next(x for x in old if x['method']==aliases[r['method']] and x['nominal']==r['nominal'])
            assert decode_threshold(r) == decode_threshold(before)


def test_calibration_rejects_misaligned_evidence():
    z = np.zeros((20, 3)); y = np.zeros(20, np.int64)
    with pytest.raises(ValueError):
        calibrate(z,y,z,y,z[:-1],z,[.9])
    with pytest.raises(ValueError):
        calibrate(z,y,z,np.full(20,3),z,z,[.9])
    with pytest.raises(ValueError):
        calibrate(z,y[:-1],z,y,z,z,[.9])


def test_adapter_logits_preserve_extreme_score_tails(tmp_path):
    model = QualityTeacher(24,3,8,4,True)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.classifier.bias.copy_(torch.tensor([1000.,0.,-1000.]))
    path = tmp_path/'head.pt'
    torch.save(dict(model=model.state_dict(),dimensions=24,classes=3,content_hidden=8,quality_hidden=4,
                    split=True,mean=np.zeros(24,np.float32),scale=np.ones(24,np.float32)),path)
    x = np.zeros((5,24),np.float32); z = adapter_logits(path,x,'cpu')
    np.testing.assert_array_equal(scores_from_logits(z),np.tile([0.,1000.,2000.],(5,1)))
    old = predict_adapter(path,x)
    assert old[0,2] == 0 and np.isfinite(scores_from_logits(z)).all()
    np.testing.assert_allclose(softmax(z.astype(float),axis=1),old)


def test_source_reference_uses_target_centers_and_reuses_cache(tmp_path,monkeypatch):
    import cpamc.adapted_scoring as run
    root = tmp_path/'run'; directory = root/'seed_42/toy/low/high'; old = tmp_path/'old/cdan/high'
    ids = np.arange(20); rng = np.random.default_rng(9); z = rng.normal(size=(20,3))
    teacher = dict(ids=ids,logits=rng.normal(size=(20,3)),embedding=rng.normal(size=(20,2)))
    centers = rng.normal(size=(3,2)); quality = rng.normal(size=(20,15)).astype(np.float32)
    atomic_npz(old/'source_reference.npz',source_ids=ids,source_logits=z)
    atomic_npz(old/'evidence.npz',ids=ids,logits=z)
    atomic_json(old/'evidence.json',dict(evidence_sha256=file_hash(old/'evidence.npz')))
    bank = old.parent.parent/'pseudo/high/bank.npz'
    atomic_npz(bank,independent_centers=centers);atomic_json(bank.with_suffix('.json'),dict(sha256=file_hash(bank)))
    expected = teacher_features(teacher['embedding'],teacher['logits'],z,centers,quality)
    calls = []
    def infer(path,features,device):
        np.testing.assert_array_equal(features,expected);calls.append(path);return features[:,:3]
    monkeypatch.setattr(run,'adapter_logits',infer)
    cfg = dict(artifact_root=str(root),previous_root=str(tmp_path/'previous'),device='cpu')
    out = source_evidence(directory,old,teacher,dict(cp=ids),quality,cfg,'identity')
    assert len(calls)==len(HEADS) and out.shape==(len(SCORERS),20,3)
    assert read_json(directory/'source_reference.json')['same_target_A_centers_as_query']
    before = file_hash(directory/'source_reference.npz')
    np.testing.assert_array_equal(out,source_evidence(directory,old,teacher,dict(cp=ids),quality,cfg,'identity'))
    assert len(calls)==len(HEADS) and file_hash(directory/'source_reference.npz')==before


def test_references_fit_only_U_and_keep_nested_subsets():
    rng = np.random.default_rng(4); z = rng.normal(size=(len(SCORERS),80,3)); ids = np.arange(80)
    u,t = np.arange(50),np.arange(50,80); uy = rng.integers(0,3,50)
    r,m = reference_records(z,ids,u,t,uy,[16,32,50],[.8,.9],42)
    changed = z.copy(); changed[:,t] *= 9
    rr,_ = reference_records(changed,ids,u,t,uy,[16,32,50],[.8,.9],42)
    assert rr==r and len(r)==len(SCORERS)*3*2
    expected = conformal_quantile(scores_from_logits(z[0,u])[np.arange(len(u)),uy],.1)
    rec = next(x for x in r if x['scorer']=='student' and x['budget']==50 and x['nominal']==.9)
    assert decode_threshold(rec)==expected and m.shape==(len(r),len(t),3)


def test_synthetic_evaluation_all_scores_and_calibrators(tmp_path,monkeypatch):
    import scripts.evaluate_adapted_scoring as ev
    rng = np.random.default_rng(23); root = tmp_path/'run'; prepared = tmp_path/'prepared'
    directory = root/'seed_42/toy/low/high'
    ids = np.arange(1084);u = np.arange(1024);t = np.arange(1024,1084);cp = np.arange(1084,1104)
    labels = rng.integers(0,3,1104); z = rng.normal(size=(len(SCORERS),len(ids),3))
    sz = rng.normal(size=(len(SCORERS),len(cp),3)); iz = rng.normal(size=(len(ids),3)); pseudo = rng.integers(0,3,len(ids))
    records = []; masks = []
    for j,scorer in enumerate(SCORERS):
        rr = calibrate(sz[j],labels[cp],z[j,u],pseudo[u],iz[u],z[0,u],[.8,.9,.95])
        records.extend(dict(scorer=scorer,**r) for r in rr)
        masks.extend(scores_from_logits(z[j,t])<=decode_threshold(r) for r in rr)
    atomic_npz(directory/'predictions/100.npz',ids=ids,u=u,t=t,logits=z,independent_logits=iz,sfcp_labels=pseudo,
               packed_sets=np.packbits(np.stack(masks),axis=2))
    atomic_json(directory/'predictions/100.json',dict(records=records))
    atomic_npz(directory/'source_reference.npz',ids=cp,logits=sz)
    refs,refm = reference_records(z,ids,u,t,labels[u],[64,1024],[.8,.9,.95],42+100)
    atomic_npz(directory/'references/100.npz',ids=ids[t],packed_sets=np.packbits(refm,axis=2))
    atomic_json(directory/'references/100.json',dict(records=refs))
    atomic_npz(prepared/'toy/metadata.npz',labels=labels,snrs=np.zeros(len(labels),np.int64))
    cfg = dict(datasets=['toy'],training_seeds=[42],sources=['low'],targets=['high'],seeds=[100],
        parent_root=str(tmp_path/'parent'),prepared_root=str(prepared),primary_scorer='split_cdan',primary_method='sfcp_independent')
    monkeypatch.setattr(ev,'verify_and_references',lambda root,cfg: None)
    monkeypatch.setattr(ev,'parent_evidence',lambda path:(dict(ids=ids,logits=z[0]),{}))
    ev.evaluate(root,cfg)
    state = read_json(root/'state.json')
    assert state['status']=='complete' and state['unlabeled_working_points']==90 and state['reference_working_points']==30
    assert (root/'reports/paired_primary.csv').exists() and (root/'reports/mechanism_across_seeds.csv').exists()
