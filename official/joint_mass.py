"""Independently reconstruct combined weights from the split forest and slot ledger."""
import numpy as np
from failure_mass import summary


def rebuild(data,ratios,duration,root,branch,failed):
    slots=data['slot_totals']
    counts=slots['counts'].numpy()
    task=slots['cells'].numpy()%5
    r=np.asarray(ratios,dtype=float)
    assert r.shape==task.shape and ((r>0)&(r<=1.125)).all()
    origin=data['segment_slots'].numpy()
    b=data['rows'][:,3].double().numpy()
    u=b*r[origin]
    safety=data['safety'].numpy()
    assert len(duration)==len(u)==len(safety) and (safety<=failed).all()
    assert (r[origin[branch]]==r[origin[root[branch]]]).all()
    idle=counts[1]
    def slotsum(mask,x):
        return np.bincount(origin[mask],weights=x[mask],minlength=len(r))
    def tasks(x):
        return np.bincount(task,weights=x,minlength=5)
    for use,g in ((branch,0),(~branch,2)):
        assert np.array_equal(slotsum(use,duration),counts[g,:,0])
    steps=slotsum(b!=1,u*duration)+r*idle[:,0]
    step_sq=slotsum(b!=1,u*u*duration)+r*r*idle[:,0]
    def pool(mask,ordinary):
        # Each ordinary terminal and low survivor has its own distinct root.
        # Other terminal leaves share the identity of their first split.
        keep=mask & ~branch
        high=mask & branch
        high_mass=np.bincount(root[high],weights=u[high])
        extra=ordinary.sum()
        root_n=np.count_nonzero(high_mass)+keep.sum()+extra
        pooled=slotsum(mask,u)+r*ordinary
        base=(r*r)@ordinary
        leaves=u[mask]
        leaf_sq=base+leaves@leaves
        root_sq=base+u[keep]@u[keep]+high_mass@high_mass
        assert np.isclose(pooled.sum(),high_mass.sum()+u[keep].sum()+r@ordinary)
        return summary(len(leaves)+extra,root_n,np.count_nonzero(pooled),pooled.sum(),
                       leaf_sq,root_sq,pooled@pooled)
    failed_mass=slotsum(failed,u)+r*idle[:,2]
    masses=dict(any=pool(failed,idle[:,2]),safety=pool(safety,idle[:,3]),
                timeout=pool(failed&~safety,idle[:,2]-idle[:,3]))
    assert np.isclose(masses['any']['mass'],masses['safety']['mass']+masses['timeout']['mass'])
    return dict(steps_by_slot=steps.tolist(),steps_by_task=tasks(steps).tolist(),
                squares_by_task=tasks(step_sq).tolist(),
                failures_by_task=tasks(failed_mass).tolist(),failure_weights=masses)
