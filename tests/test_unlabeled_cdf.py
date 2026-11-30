import numpy as np
from cpamc.unlabeled_cdf import SourceReference,posterior,scores_from_logits,estimate_cdf,threshold_from_cdf,mix_pairs,fit_pseudocal_temperature,cdf_mass
from cpamc.scores import conformal_quantile


def test_hand_cdf_and_one_hot_quantile():
    s=np.array([[.1,.8],[.3,.7],[.2,.9],[.4,.6]])
    q=np.array([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    source=SourceReference(np.arange(4),s,np.array([0,1,0,1]),np.ones(4))
    f=estimate_cdf(s,q,source,q,False)
    expected=np.array([(np.array([.1,.7,.2,.6])<=t).mean() for t in f['grid']])
    np.testing.assert_array_equal(f['projected'],expected)
    assert threshold_from_cdf(f,.6,4)==conformal_quantile(np.array([.1,.7,.2,.6]),.4)
    dr=estimate_cdf(s,q,source,q,True)
    np.testing.assert_array_equal(dr['residual'],np.zeros(len(dr['grid'])))
    np.testing.assert_array_equal(dr['projected'],f['projected'])


def test_source_residual_manual_and_no_correction():
    s=np.array([[.1,.8],[.3,.7]])
    q=np.full((2,2),.5)
    ref=SourceReference(np.arange(2),s,np.array([0,0]),np.array([1.,2.]))
    f=estimate_cdf(s,q,ref,q,True)
    expected=[]
    for t in f['grid']:
        a=((s[:,0]<=t)*ref.weights).mean()
        b=((s<=t)*q*ref.weights[:,None]).sum()/2
        expected.append(a-b)
    np.testing.assert_allclose(f['residual'],expected,atol=1e-15)
    assert (np.diff(f['projected'])>=0).all() and f['projected'][-1]==1
    plain=estimate_cdf(s,q,ref,q,False)
    np.testing.assert_array_equal(plain['raw'],plain['base'])


def test_temperature_one_and_canonical_order():
    rng=np.random.default_rng(9);z=rng.normal(size=(12,3));s=scores_from_logits(z);q=posterior(z)
    np.testing.assert_array_equal(q,posterior(z,1.))
    labels=z.argmax(1);weights=rng.uniform(.01,2,len(z));ref=SourceReference(np.arange(12),s,labels,weights)
    a=estimate_cdf(s,q,ref,q,True)
    order=rng.permutation(len(z));ref2=SourceReference(ref.ids[order],s[order],labels[order],weights[order])
    b=estimate_cdf(s[order],q[order],ref2,q[order],True)
    for key in ('grid','raw','projected'):np.testing.assert_array_equal(a[key],b[key])
    left,right,y=mix_pairs(ref.ids,z,17)
    l2,r2,y2=mix_pairs(ref.ids[order],z[order],17)
    np.testing.assert_array_equal(ref.ids[left],ref.ids[order][l2])
    np.testing.assert_array_equal(ref.ids[right],ref.ids[order][r2])
    np.testing.assert_array_equal(y,y2)


def test_pseudocal_empty_and_positive_optimization():
    cfg=dict(temperature_bounds=[.05,20.],temperature_max_iterations=500,temperature_tolerance=1e-6,temperature_boundary_log_tolerance=1e-4)
    assert not fit_pseudocal_temperature(np.empty((0,2)),np.array([],int),cfg)['available']
    z=np.array([[3.,0.],[1.,0.],[0.,3.],[0.,1.]])
    result=fit_pseudocal_temperature(z,np.array([0,1,1,0]),cfg)
    assert result['available'] and .05<=result['temperature']<=20 and result['converged']


def test_dr_statistic_independent_of_chunk_boundaries():
    # Dyadic masses keep this exact, so a discrepancy cannot hide behind tolerance.
    s=np.arange(24,dtype=float).reshape(8,3)/10
    q=np.tile([.5,.25,.25],(8,1));labels=np.arange(8)%3;weights=np.tile([.5,1.,1.5,2.],2)
    ref=SourceReference(np.arange(8),s,labels,weights)
    whole=estimate_cdf(s,q,ref,q,True)
    raw=np.zeros_like(whole['grid'])
    for take in (np.arange(0,1),np.arange(1,4),np.arange(4,8)):
        raw+=cdf_mass(s[take],q[take],whole['grid'],8)
        raw+=cdf_mass(s[take,labels[take]],weights[take],whole['grid'],8)
        raw-=cdf_mass(s[take],q[take]*weights[take,None],whole['grid'],8)
    np.testing.assert_array_equal(raw,whole['raw'])
