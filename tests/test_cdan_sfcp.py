import numpy as np
import torch

from cpamc.cdan_sfcp import (Reverse, conditional_features, DomainDiscriminator,
                             domain_loss, prototype_labels, calibrate, METHODS)
from cpamc.unlabeled_cdf import scores_from_logits
from cpamc.scores import conformal_quantile
from cpamc.uda_shift_baselines import decode_threshold


def test_reversal_and_outer_product_gradients():
    x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
    z=torch.tensor([[.2,.3],[.4,.1]],requires_grad=True)
    c=conditional_features(x,z,.4)
    expected=(torch.softmax(z,1).detach()[:,:,None]*x.detach()[:,None,:]).flatten(1)
    torch.testing.assert_close(c,expected)
    c.sum().backward()
    torch.testing.assert_close(x.grad,torch.full_like(x,-.4))
    assert z.grad is None


def test_discriminator_updates_with_and_without_feature_reversal():
    torch.manual_seed(9)
    d=DomainDiscriminator(3,2,8);d.eval()
    x=torch.randn(6,3,requires_grad=True);z=torch.randn(6,2,requires_grad=True)
    loss,acc=domain_loss(d,x,z,3,1.)
    loss.backward();negative=x.grad.clone()
    assert 0<=acc<=1 and torch.isfinite(loss)
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in d.parameters())
    d.zero_grad();x.grad=None
    loss,_=domain_loss(d,x,z,3,-1.)
    loss.backward()
    torch.testing.assert_close(x.grad,-negative)
    assert z.grad is None


def test_centroids_are_fitted_on_A_and_query_independent():
    a=np.array([[1.,0.],[.8,.1],[0.,1.],[.1,.8]])
    z=np.array([[4.,0.],[4.,0.],[0.,4.],[0.,4.]])
    q=np.array([[.9,.1],[.1,.9],[.6,.4]])
    labels,centers=prototype_labels(a,z,q)
    np.testing.assert_array_equal(labels,[0,1,0])
    perm=[2,0,1];r,c=prototype_labels(a[::-1],z[::-1],q[perm])
    np.testing.assert_array_equal(r,labels[perm]);np.testing.assert_allclose(c,centers)
    r,_=prototype_labels(a,z,np.r_[q,[[100.,-100.]]])
    np.testing.assert_array_equal(r[:len(q)],labels)


def test_sfcp_one_hot_reduces_to_true_label_split_calibration():
    rng=np.random.default_rng(12);cs=rng.normal(size=(30,3));u=rng.normal(size=(40,3))
    source_y=rng.integers(0,3,30);pseudo=rng.integers(0,3,40)
    labels={m:pseudo for m in ['sfcp_shared_features','sfcp_independent','independent_argmax']}
    records,cdf=calibrate(np.arange(30),cs,source_y,np.ones(30),u,labels,[.8,.9,.95])
    scores=scores_from_logits(u)
    for r in records:
        if r['method'] in labels:
            assert decode_threshold(r)==conformal_quantile(scores[np.arange(40),pseudo],1-r['nominal'])
    assert len(records)==len(METHODS)*3
    assert np.all(np.diff(cdf['cdfs'],axis=1)>=-1e-12)


def test_source_and_query_permutation_preserve_thresholds():
    rng=np.random.default_rng(4);s=rng.normal(size=(35,4));u=rng.normal(size=(45,4))
    sy=rng.integers(0,4,len(s));w=rng.uniform(.1,2,len(s));sid=np.arange(len(s))
    labels={m:rng.integers(0,4,len(u)) for m in ['sfcp_shared_features','sfcp_independent','independent_argmax']}
    a,_=calibrate(sid,s,sy,w,u,labels,[.9])
    si=rng.permutation(len(s));ui=rng.permutation(len(u))
    b,_=calibrate(sid[si],s[si],sy[si],w[si],u[ui],{k:v[ui] for k,v in labels.items()},[.9])
    assert a==b


def test_array_training_resume_and_cdan_checkpoint(tmp_path,monkeypatch):
    from cpamc import cdan_training as tr
    from cpamc.utils import read_json
    torch.set_num_threads(1)
    rng=np.random.default_rng(7)
    x=rng.normal(size=(8,2,128)).astype(np.float32);y=np.arange(8)%2
    vx=rng.normal(size=(6,2,128)).astype(np.float32);vy=np.arange(6)%2
    cfg=dict(device='cpu',inference_batch=6,train_batch=4,domain_hidden=8,
             adapt_learning_rate=.0001,domain_learning_rate=.001,learning_rate=.001,
             weight_decay=.0001,scheduler_patience=3,adapt_epochs=1,teacher_max_epochs=2,
             teacher_patience=6,domain_weight=1.,seed=99,grl_gamma=10.,min_delta=.0001)
    a=tr.train_arrays(x,y,vx,vy,cfg,tmp_path/'full','test',11,2)
    save=tr.save_checkpoint
    def interrupt(path,value):
        save(path,value)
        if path.name=='last.pt':raise InterruptedError('Simulated interruption at epoch boundary')
    monkeypatch.setattr(tr,'save_checkpoint',interrupt)
    try:tr.train_arrays(x,y,vx,vy,cfg,tmp_path/'resume','test',11,2)
    except InterruptedError:pass
    else:raise AssertionError('Interruption was not exercised')
    monkeypatch.setattr(tr,'save_checkpoint',save)
    b=tr.train_arrays(x,y,vx,vy,cfg,tmp_path/'resume','test',11,2)
    first=torch.load(a,map_location='cpu',weights_only=False)['model']
    second=torch.load(b,map_location='cpu',weights_only=False)['model']
    for key in first:torch.testing.assert_close(first[key],second[key],rtol=0,atol=0)
    c=tr.train_arrays(x,y,vx,vy,cfg,tmp_path/'cdan','test',11,2,a,x[:4])
    record=read_json(c.parent/'training.json')
    assert record['target_labels_used'] is False and record['target_U_T_inputs_used'] is False
    assert record['history'][0]['finite_updates']>0
