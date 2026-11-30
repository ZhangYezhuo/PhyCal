import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
from scipy.stats import norm

from cpamc.shift_calibrators import (OTCDFObjective, fit_ot_cdf, quantile_with_atom,
                                     qtc_threshold, ecp_threshold)
from cpamc.scores import conformal_quantile
from cpamc.unlabeled_cdf import scores_from_logits


def test_atom_exact_split_cp_and_endpoints():
    s = np.array([.1, .2, .2, .5, 1., 3., 4., 5., 6.])
    for level in (.1, .5, .8, .9, .95):
        assert quantile_with_atom(s, np.ones(len(s)), level) == conformal_quantile(s, 1-level)
    assert quantile_with_atom(s, np.ones(len(s)), 0) == -np.inf
    assert quantile_with_atom(s, np.ones(len(s)), 1) == np.inf
    assert quantile_with_atom([1, 3], [1, 3], .5) == 3
    assert quantile_with_atom([1, 3], [1, 3], .9) == np.inf


def test_qtc_hand_computed_and_confidence_ties():
    # Source max probabilities .55,.65,.75,.85, target .6,.7,.8,.9.
    ps = np.array([[v,1-v] for v in (.55,.65,.75,.85)])
    pt = np.array([[v,1-v] for v in (.6,.7,.8,.9)])
    y = np.array([0,1,0,1])
    threshold, d = qtc_threshold(np.log(ps), y, np.log(pt), .75)
    assert d['beta_target'] == .5
    assert d['beta_source'] == .5
    assert d['beta'] == .5
    assert np.isclose(threshold, -np.log(.35))
    _, d = qtc_threshold(np.zeros((5,2)), np.zeros(5,int), np.zeros((7,2)), .9)
    assert d['beta_target'] == 0 and d['beta_source'] == 1


def test_ecp_identity_and_log_coordinate_equivalence():
    source = np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,1.])
    t, d = ecp_threshold(source, np.tile([15.,0.,-2.],(15,1)), .8)
    assert d['identity'] and t == conformal_quantile(source,.2)
    z = np.zeros((15,11))
    t,d = ecp_threshold(source,z,.8)
    assert np.isclose(d['scale'], np.log(11))
    base = conformal_quantile(source,.2)
    np.testing.assert_array_equal(scores_from_logits(z)<=t,
        softmax(z,axis=1)*d['scale']>=np.exp(-base))


def test_ot_gradient_and_independent_gaussian_quadrature():
    source = np.array([.1,.4,.9,1.8,3.])
    target = np.array([[.3,1.2],[.5,1.8],[.8,2.4],[.4,2.]])
    obj = OTCDFObjective.build(source,target)
    theta = np.array([-.7,.3,.8,-.3,.4])
    val, grad = obj.value_gradient(theta)
    eps=1e-6
    fd=np.array([(obj.value_gradient(theta+np.eye(5)[i]*eps)[0]
                  -obj.value_gradient(theta-np.eye(5)[i]*eps)[0])/(2*eps) for i in range(5)])
    np.testing.assert_allclose(grad,fd,atol=2e-8,rtol=2e-6)
    w=softmax(theta)
    def integrand(x):
        f=np.sum(w[obj.source<=x])
        bounded=-np.expm1(-target)
        low=np.mean(bounded.max(1)<=x);high=np.mean(bounded.min(1)<=x)
        density=np.sum(w*(norm.pdf((x-obj.source)/obj.bandwidth)
                         +norm.pdf((x+obj.source)/obj.bandwidth)
                         +norm.pdf((x-2+obj.source)/obj.bandwidth)))/obj.bandwidth
        return density*.5*(abs(f-low)+abs(f-high)+high-low)
    reference=sum(quad(integrand,a,b,epsabs=1e-11)[0] for a,b in zip(obj.knots[:-1],obj.knots[1:]))
    np.testing.assert_allclose(val,reference,atol=2e-10)
    np.testing.assert_allclose(np.asarray(obj.kernel.sum(0)),1,atol=1e-12)


def test_ot_optimization_order_invariance_and_no_target_metadata():
    rng=np.random.default_rng(42)
    source=np.sort(rng.uniform(.05,3,40));target=rng.uniform(.1,4,(55,3))
    cfg=dict(bandwidth_scale=.1,max_iterations=250,function_tolerance=1e-10,gradient_tolerance=1e-7)
    w,d=fit_ot_cdf(source,target,cfg,7)
    perm=rng.permutation(len(source))
    v,e=fit_ot_cdf(source[perm],target[::-1],cfg,7)
    np.testing.assert_allclose(v,w[perm],rtol=0,atol=1e-12)
    assert d==e and d['final_objective']<=d['initial_objective']
    assert np.all(w>0) and np.isclose(w.sum(),len(source))


def test_extreme_logits_remain_finite_and_bounded_coordinate_has_ties():
    source=np.array([0.,1e-14,1.,40.,100.,1000.])
    target=np.array([[0.,1000.],[.1,40.],[1.,100.]])
    o=OTCDFObjective.build(source,target)
    f,g=o.value_gradient(np.zeros(len(source)))
    assert np.isfinite(f) and np.isfinite(g).all()
