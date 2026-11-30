"""Retrospective joint coverage/cardinality evaluation, never threshold selection."""
import numpy as np


def upper_envelope(*curves):
    """Upper concave hull: expected tradeoffs from randomizing baseline policies.

    Labels describe this empirical reference after predictions are sealed. The
    hull is a stronger descriptive comparator than a single threshold curve;
    choosing its vertices using test labels is not a deployable policy.
    """
    points = np.concatenate([np.column_stack((c['ass'],c['coverage'])) for c in curves])
    if not np.isfinite(points).all():raise ValueError('Finite curve points required')
    points = points[np.lexsort((-points[:,1],points[:,0]))]
    _, ix = np.unique(points[:,0],return_index=True)
    points = points[ix]
    hull=[]
    for p in points:
        while len(hull)>1:
            a,b=hull[-2:]
            cross=(b[0]-a[0])*(p[1]-b[1])-(b[1]-a[1])*(p[0]-b[0])
            if cross < -1e-14:break
            hull.pop()
        hull.append(p)
    hull=np.asarray(hull)
    if (np.diff(hull[:,1]) < -1e-12).any():raise ValueError('Monotone complete baseline curves required')
    return dict(ass=hull[:,0],coverage=hull[:,1])


def equal_budget_gain(curve, ass, coverage):
    """Vertical gain and horizontal saving against a polygonal reference."""
    x,y=np.asarray(curve['ass']),np.asarray(curve['coverage'])
    if not x[0]-1e-12 <= ass <= x[-1]+1e-12:raise ValueError('ASS outside reference')
    if not y[0]-1e-12 <= coverage <= y[-1]+1e-12:raise ValueError('Coverage outside reference')
    reference=float(np.interp(ass,x,y))
    # Exact plateau levels use their first point. Interpolating above a plateau
    # starts at its last point, so removing duplicate y values would be wrong.
    right=min(int(np.searchsorted(y,coverage,side='left')),len(y)-1)
    if right==0 or y[right]==coverage:
        cost=float(x[right])
    else:
        left=right-1
        cost=float(x[left]+(coverage-y[left])/(y[right]-y[left])*(x[right]-x[left]))
    delta=100*(coverage-reference)
    return dict(reference_coverage=reference,coverage_lift_pp=delta,
                reference_ass_at_coverage=cost,ass_saving=cost-ass,
                frontier_position='above' if delta>1e-9 else 'below' if delta < -1e-9 else 'on')


def deterministic_dominance(curves, ass, coverage, tolerance=1e-12):
    """Whether an actual baseline point weakly improves both, one strictly."""
    for curve in curves:
        x,y=np.asarray(curve['ass']),np.asarray(curve['coverage'])
        eligible=(x<=ass+tolerance)&(y>=coverage-tolerance)
        strict=(x<ass-tolerance)|(y>coverage+tolerance)
        if (eligible&strict).any():return True
    return False
