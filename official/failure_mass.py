"""Descriptive concentration of terminal loss, before stochastic PPO draws."""
import numpy as np


def summary(events,roots,slots,mass,leaf_sq,root_sq,slot_sq):
    assert 0<=roots<=events and ((mass==0)==(events==0))
    assert 0<=leaf_sq<=root_sq+1e-6
    if slot_sq is not None:
        assert 0<=slots<=roots and root_sq<=slot_sq+1e-6
    else:
        assert slots is None
    def ess(q,n):
        if q is None:
            return None
        v=float(mass)**2/float(q) if q else 0.
        assert v<=n+1e-5 and (v>0)==(n>0)
        return v
    return dict(events=int(events),roots=int(roots),slots=int(slots) if slots is not None else None,
                mass=float(mass),leaf_sq=float(leaf_sq),root_sq=float(root_sq),
                slot_sq=float(slot_sq) if slot_sq is not None else None,
                leaf_ess=ess(leaf_sq,events),root_ess=ess(root_sq,roots),slot_ess=ess(slot_sq,slots))


def from_counts(counts,weights):
    """No branching. A slot may be drawn repeatedly, always with the same weight."""
    counts=np.asarray(counts,dtype=float)
    weights=np.asarray(weights,dtype=float)
    assert len(counts)==len(weights) and (weights>0).all() and (counts>=0).all()
    mass=weights*counts
    sq=mass@weights
    return summary(counts.sum(),counts.sum(),np.count_nonzero(counts),mass.sum(),sq,sq,mass@mass)


def from_cohort(weighted_leaves,weighted_roots,initial_slots):
    a=np.asarray(weighted_leaves,dtype=float)
    b=np.asarray(weighted_roots,dtype=float)
    assert (a>=0).all() and (b>=0).all() and np.isclose(a.sum(),b.sum())
    c=np.bincount(initial_slots,weights=b)
    return summary(np.count_nonzero(a),np.count_nonzero(b),np.count_nonzero(c),a.sum(),a@a,b@b,c@c)


def combine(parts):
    """Independent catalogs and disjoint root and slot ids on the two ranks."""
    def add(key):
        x=[p[key] for p in parts]
        if None in x:
            assert all(a is None for a in x)
            return None
        return sum(x)
    return summary(*(add(key) for key in ('events','roots','slots','mass','leaf_sq','root_sq','slot_sq')))
