"""Label-free target CDF estimation and source-reference residual correction."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize_scalar
from sklearn.isotonic import isotonic_regression


def scores_from_logits(logits):
    z=np.asarray(logits,np.float64)
    if z.ndim!=2 or not np.isfinite(z).all():raise ValueError('Finite classification logits required')
    return logsumexp(z,axis=1,keepdims=True)-z


def posterior(logits,temperature=1.):
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite temperature required')
    return softmax(np.asarray(logits,np.float64)/temperature,axis=1)


def fit_pseudocal_temperature(mixed_logits,hard_labels,cfg):
    z=np.asarray(mixed_logits,np.float64);y=np.asarray(hard_labels,np.int64)
    if not len(y):return dict(available=False,reason='no_cross_predicted_class_pairs',temperature=None)
    if z.ndim!=2 or len(z)!=len(y) or not np.isfinite(z).all():raise ValueError('Invalid mixed logits')
    lower,upper=np.log(cfg['temperature_bounds'])
    def objective(log_t):
        scaled=z/np.exp(log_t)
        return float((logsumexp(scaled,axis=1)-scaled[np.arange(len(y)),y]).mean())
    result=minimize_scalar(objective,method='bounded',bounds=(lower,upper),
        options=dict(xatol=cfg['temperature_tolerance'],maxiter=cfg['temperature_max_iterations']))
    available=bool(result.success and np.isfinite(result.fun) and np.isfinite(result.x))
    return dict(available=available,temperature=float(np.exp(result.x)) if available else None,
        converged=bool(result.success),iterations=int(result.nit),mixed_pseudo_nll=float(result.fun),
        boundary_hit=bool(min(abs(result.x-lower),abs(result.x-upper))<=cfg['temperature_boundary_log_tolerance']),
        reason=None if available else 'temperature_optimization_failed')


def mix_pairs(ids,logits,seed):
    """Pair canonical IDs globally once; do not depend on caller row ordering."""
    ids=np.asarray(ids,np.int64);z=np.asarray(logits)
    if len(np.unique(ids))!=len(ids) or len(ids)!=len(z):raise ValueError('Unique aligned adaptation IDs required')
    canonical=np.argsort(ids,kind='stable');partner=np.random.default_rng(seed).permutation(len(ids))
    left,right=canonical,canonical[partner]
    pseudo=z.argmax(1);keep=pseudo[left]!=pseudo[right]
    return left[keep],right[keep],pseudo[left[keep]]


def cdf_mass(scores,mass,grid,normalizer):
    s=np.asarray(scores,np.float64).ravel();w=np.asarray(mass,np.float64).ravel()
    if s.shape!=w.shape or not np.isfinite(s).all() or not np.isfinite(w).all() or (w<0).any() or normalizer<=0:
        raise ValueError('Aligned finite scores, nonnegative masses and positive normalizer required')
    keep=w>0;s,w=s[keep],w[keep]
    order=np.lexsort((w,s));s,w=s[order],w[order]
    cumulative=np.r_[0.,np.cumsum(w,dtype=np.float64)]
    return cumulative[np.searchsorted(s,grid,side='right')]/normalizer


@dataclass(frozen=True)
class SourceReference:
    ids: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    weights: np.ndarray


def estimate_cdf(target_scores,target_posterior,source:SourceReference,source_posterior,correct):
    """No target label or metadata argument. Scores stay fixed when posterior changes."""
    st,qt=np.asarray(target_scores,float),np.asarray(target_posterior,float)
    ss,qs=np.asarray(source.scores,float),np.asarray(source_posterior,float)
    if st.shape!=qt.shape or ss.shape!=qs.shape or st.shape[1]!=ss.shape[1]:raise ValueError('CDF score/posterior shape mismatch')
    for q in (qt,qs):
        if not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1):raise ValueError('Posterior simplex required')
    grid=np.unique(np.r_[st.ravel(),ss.ravel()])
    base=cdf_mass(st,qt,grid,len(st))
    residual=np.zeros(len(grid),float)
    if correct:
        labels=np.asarray(source.labels,np.int64);w=np.asarray(source.weights,float)
        if labels.shape!=(len(ss),) or w.shape!=(len(ss),) or (labels<0).any() or (labels>=ss.shape[1]).any():
            raise ValueError('Aligned source labels and weights required')
        actual=cdf_mass(ss[np.arange(len(ss)),labels],w,grid,len(ss))
        predicted=cdf_mass(ss,qs*w[:,None],grid,len(ss))
        residual=actual-predicted
    raw=base+residual;clipped=np.clip(raw,0.,1.)
    projected=np.asarray(isotonic_regression(clipped,y_min=0.,y_max=1.,increasing=True)) if correct else clipped.copy()
    projected[-1]=1.
    if not np.isfinite(projected).all() or (np.diff(projected)<-1e-12).any():raise RuntimeError('Invalid projected CDF')
    diag=dict(raw_out_of_range_fraction=float(((raw<0)|(raw>1)).mean()),
        raw_monotonicity_violations=int((np.diff(raw)<-1e-12).sum()),
        residual_min=float(residual.min()),residual_max=float(residual.max()),
        projection_max_absolute_change=float(np.max(np.abs(projected-raw))),
        isotonic_max_absolute_change=float(np.max(np.abs(projected-clipped))))
    return dict(grid=grid,base=base,residual=residual,raw=raw,projected=projected,diagnostics=diag)


def threshold_from_cdf(estimate,nominal,n_target):
    level=min(1.,float(nominal)*(1+1/n_target))
    index=int(np.searchsorted(estimate['projected'],level,side='left'))
    if index>=len(estimate['grid']):return float('inf')
    return float(estimate['grid'][index])
