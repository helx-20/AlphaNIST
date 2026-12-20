from reset_report import *

torch.set_num_threads(2)
cells=torch.arange(35)
q=distributions(cells,torch.linspace(0,1,35))
def synthetic(mode,seed):
    slots=draw_reset(cells,q[mode],seed,512)
    idx=slots[1:]
    r=dict(seed=seed,mode=mode,sha='test',factor=.9,attempted_slots=slots.tolist(),
           flags=['abnormal','assembly_contact_force','oob','success','time_out'],
           lane=list(range(1,2560)),excluded=1,slots=idx.tolist(),tag=(cells[idx]//5).tolist(),
           task=torch.tensor(PHYSICAL)[cells[idx]%5].tolist(),
           iw=(q['uniform']/q[mode])[idx].tolist(),length=[2]*2559,
           charged_steps=[1025]+[1024]*4,
           outcome=[[1,0,0,1,0],[0,0,0,0,1]]+[[0,0,0,1,0]]*2557)
    return audit(r,cells,q,'test')
cube=np.array([[synthetic(m,k) for k in range(8)] for m in MODES])
d=compare(cube)['all']
u=d['uniform']
assert u['excluded']==8 and u['failed']==16 and u['valid_steps']==2559*2*8
assert u['charged_steps']==5121*8 and u['sim_steps']==2560*375*8
assert u['iw_ess']==u['valid'] and u['iw_failure_rate']==u['failure_rate']
assert d['beta3']['failed_diff_seed_interval']==[0.,0.]
