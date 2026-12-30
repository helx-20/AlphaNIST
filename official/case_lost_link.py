"""Training only. Join every historically unsolved start to separate arm and gripper controls."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from case_motion_rows import merged,verify,population,MODES,ARMS,HERE,digest,value
from case_train_check import read,describe
from case_gate_code import KEYS as BITS


def run(root,lab,file,gate=None):
    files={}
    def load(f):
        files[f]=digest(HERE/f)
        return json.loads((HERE/f).read_bytes())
    orig=load("caseJoint119.json")
    mech=load("caseMech119formal.json")
    ref=load("caseMotion119.json")
    bank=load("caseTrain119exposure.json")
    assert files["caseTrain119exposure.json"]==orig["mechanical_source"]
    hist=np.fromfile(file,dtype=np.uint8)
    assert digest(file)=='05a478cdd95f6e2125dc8b4e066493df5ae9860a23c651f6cb8f8290b650f244' and len(hist)==262144 and hist.sum()==73 and hist.max()==1
    data,cert,state=read(root,'formal','b')
    assert describe(data,cert,'formal')==mech
    c=state['cells'].numpy()
    trials=np.stack([x['y'] for x in data],1)
    force=np.packbits(trials[:,:,2],axis=1,bitorder='little').ravel()
    assert hashlib.sha256(force.tobytes()).hexdigest()==orig['force']==bank['mechanical']
    speed=trials[:,:,1]
    names={i:'T%02d'%(j+1) for j,i in enumerate(np.flatnonzero(force))}
    for j,i in enumerate(np.flatnonzero((force==0)&speed.any(1))):
        names[i]='V%02d'%(j+1)
    seq,proof=verify(root,lab,'formal','a')
    assert ref['proof']==value(proof)
    z=merged(seq,0)
    summary,edge=population(z)
    assert value(summary)==ref['training']['total']
    assert hashlib.sha256(edge.tobytes()).hexdigest()==orig['edge']==ref['training']['mask']
    assert ref['labels']==[[m,r] for m in MODES for r in ARMS]
    np.testing.assert_allclose(z['pos'][:,0],state['state'].numpy()[:,59:62],atol=2.e-5,rtol=0)
    assert not z['outside'].any()
    if gate is not None:
        code=np.fromfile(gate,np.uint8)
        table=load("caseGate119.json")
        assert len(code)==len(c) and digest(gate)==table['training']['mask']
        np.testing.assert_array_equal(force>0,(code&128)>0)
    rows={}
    ix=np.flatnonzero(hist)
    for j,i in enumerate(ix):
        key='H%02d'%(j+1)
        trace=orig['rows'][key]
        assert (trace['task'],trace['label'],trace['motion'],trace['hold'])==(c[i]%5,c[i]//5,edge[i],force[i])
        flags=z['all_flags'][i]
        steps=z['n'][i]
        done=flags[:,1:5].any(1)
        assert (steps[~done]==24).all() and not flags[:,[0,5]].any()
        v=np.stack([x['aux'][i,:7] for x in data]).astype(float)
        assert np.array_equal(np.max(np.abs(v),axis=1)>1,speed[i])
        if force[i]:
            assert trace['history']==bank['rows'][names[i]]['history']
        rows[key]=dict(alert=names.get(i),first_abnormal=speed[i],joint=1+np.abs(v).argmax(1),
            ratios=np.abs(v).max(1),first_force=trials[i,:,2],n=steps,flags=flags.astype(int),side=z['side'][i].astype(int),
            distance_mm=np.linalg.norm(z['first'][i]-z['pos'][i],axis=1)*1000,
            won=trace['won'],group=trace['group'],task=trace['task'],label=trace['label'],
            static=[] if gate is None else [k for b,k in enumerate(BITS) if code[i]&(1<<b)])
    return value(dict(proof=files,cohort=digest(file),controls=ref['labels'],
                     flags=['solver_fault','abnormal','assembly_contact_force','oob','success','time_out'],
                     side=['x-','y-','z-','x+','y+','z+'],rows=rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
