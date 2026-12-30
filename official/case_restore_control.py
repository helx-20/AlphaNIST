"""Paired arm controls for evaluation only. Keep the restore tests separate from the original outcomes."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from case_motion_rows import merged,verify,population,MODES,ARMS,HERE,digest,value,collect,SEEDS


def run(root,lab):
    prior=json.loads((HERE/'caseMotion119.json').read_bytes())
    history=json.loads((HERE/'caseHistory119.json').read_bytes())
    data,doc=verify(root,lab,'formal','a')
    assert prior['proof']==value(doc)
    old,proof=collect(root)
    assert proof==history['prior']==prior['evaluation']['proof']
    pieces=[]
    for j,seed in enumerate(SEEDS):
        assert doc['banks'][j+1]==digest(root/'fiveBanks'/str(seed)/'bank.pt')
        q=merged(data,j+1)
        np.testing.assert_array_equal(q['slot'][:,0],old['slot'][j].ravel())
        pieces.append(q)
    a=old['a'].reshape(-1,14)
    n=old['n'].reshape(-1,14)
    g=old['slotid'].ravel()
    z={key:np.concatenate([q[key] for q in pieces]) for key in pieces[0]}
    assert value(population(z)[0])==prior['evaluation']['total']
    ids=np.setdiff1d(np.unique(g),np.unique(g[(a==0).any(1)]))
    assert len(ids)==13
    rows={}
    for j,i in enumerate(ids):
        key='R%02d'%(j+1)
        r=history['rows'][j]
        ix=g==i
        assert r['id']==j+1 and r['attempts']==ix.sum() and r['bank']==i//8192+1
        if key in prior['evaluation']['rows']:
            assert np.array_equal(n[ix,6],prior['evaluation']['rows'][key]['length'])
        flags=z['all_flags'][ix]
        steps=z['n'][ix]
        assert not flags[:,:,[0,5]].any()
        assert (steps[~flags.any(2)]==24).all()
        end=[dict(arm=m+'/'+p,n=steps[:,t],flags=flags[:,t].astype(int)) for t,(m,p) in enumerate((m,p) for m in MODES for p in ARMS)]
        rows[key]=dict(attempts=ix.sum(),controls=end,original=a[ix,6],length=n[ix,6])
    return value(dict(motion=digest(HERE/'caseMotion119.json'),history=digest(HERE/'caseHistory119.json'),
        flags=['solver_fault','abnormal','assembly_contact_force','oob','success','time_out'],rows=rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
