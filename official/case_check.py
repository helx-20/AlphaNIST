"""Validate the three independent diagnostics against the original case list. No model changes."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from case_replay import source,KEY,EVAL,PREVIOUS,MODEL,COLS,INITIAL,AUX,MODES,digest,SEEDS,SUMMARY
from case_original import classify,FLAGS,win
from pose_check import metrics,safety

COLLECTOR='48a28ea787bdade7f88f66342d941f4817196c9bd6b529e3a7b0646e184ffbd8'


def validate(q,row,mode):
    assert mode in MODES and row['flags']==FLAGS and row['sha']==MODEL
    assert q['row']==row and q['seed']==row['seed'] and q['model']==MODEL
    assert q['collector']==COLLECTOR and q['prior']==PREVIOUS and q['source']==EVAL and q['mode']==mode
    assert q['cols']==list(COLS) and q['init_schema']==list(INITIAL) and q['aux_schema']==list(AUX)
    start,limit,x,a=(q[k].numpy() for k in ('initial','limits','frames','aux'))
    for v in [start,limit,x,a]:
        assert v.dtype==np.float32 and np.isfinite(v).all()
    assert start.shape==(2560,len(INITIAL)) and limit.shape==(2560,7) and (limit>0).all()
    d=np.linalg.norm(start[:,:2],axis=1)
    p=np.column_stack((d,start[:,2],np.abs(start[:,3:5]).sum(1)))
    # Published start features and the observation digest must still be bit-identical (require_same).
    # This is the second, independent Euler calculation made by the diagnostic only.
    measured=np.asarray(row['start_xy_z_tilt'])
    np.testing.assert_allclose(p[:,:2],measured[:,:2],atol=2e-7,rtol=1e-6)
    error=np.abs(p[:,2]-measured[:,2])
    if row['seed'] in SEEDS:
        assert error.max() < 1.e-4
    else:
        np.testing.assert_allclose(p[:,2],measured[:,2],atol=2e-7,rtol=1e-6)
    for threshold,col in ((.0025,0),(.001,1),(.025,2)):
        np.testing.assert_array_equal(p[:,col]<threshold,measured[:,col]<threshold)
    y=np.asarray(row['outcome'])
    assert y.shape==(2560,5) and np.isin(y,[0,1]).all()
    y=y.astype(bool)
    n=np.asarray(row['length'])
    assert n.shape==(2560,) and n.dtype.kind in 'iu'
    begin=n.cumsum()-n
    end=begin+n-1
    assert x.shape==(n.sum(),len(COLS)) and a.shape==(n.sum(),len(AUX))
    if mode=='policy':
        assert row['factor']==.9
        code=classify(y,n)
    else:
        assert row['model']=='no_policy' and row['factor'] is None and row['control']==mode
        assert (n==1).all() and not y[:,4].any()
        assert (a[:,7:14]==0).all() and (a[:,14]==(1 if mode=='open' else -1)).all()
        code=None
    state=metrics(x)
    triggered=safety(x,state)
    bits=np.column_stack(((np.abs(a[:,:7])>1).any(1),triggered))
    np.testing.assert_array_equal(bits[end],y[:,:4])
    bits[end]=False
    assert not bits.any()
    return dict(x=x,aux=a,start=start,limit=limit,pos=state,n=n,y=y,code=code,b=begin,e=end,euler=[int((error>2e-7).sum()),float(error.max())])


def require_same(row,old,mode):
    assert row['seed']==old['seed']
    assert all(row[k]==old[k] for k in ('sha','initial','names','flags','excluded','lane','task','slots',
                                        'tag','start_xy_z_tilt'))
    assert row['excluded']==0 and row['lane']==list(range(2560))
    if mode=='policy':
        assert row['model']==old['model'] and row['factor']==old['factor']


def batches(root,seed,mode):
    folder,_,_,record,bank=source(root,seed,1,mode)
    orig=json.loads((folder/(KEY+'.json')).read_bytes())
    key='case119c'+mode
    base=root/key/str(seed)
    new=base/(key+'.json')
    r=json.loads(new.read_bytes())
    assert r['bank']==orig['bank']==bank and r['info']==orig['info']
    assert r['horizon_steps']==orig['horizon_steps']==375 and r['quick_per_task']==orig['quick_per_task']==4096
    assert len(r['trials'])==len(orig['trials'])==8
    name=f'five-{key}-{seed}'
    log=Path(name+'.log')
    lines=log.read_text(errors='replace').splitlines()
    assert lines.count(f'EVAL_VERIFIED {name} 1')==1 and lines.count(f'EVAL_FILES {name} {digest(new)}')==1
    items=[x.split()[1:] for x in lines if x.startswith('CASE_BATCH ')]
    starts=[x for x in lines if x.startswith('CASE_MECHANICAL ')]
    assert len(items)==8
    assert sum(x.startswith('EVAL_DONE 2560 ') for x in lines)==(8 if mode=='policy' else 0)
    assert len(starts)==(0 if mode=='policy' else 8)
    for i,(row,old) in enumerate(zip(r['trials'],orig['trials'],strict=True)):
        assert row['seed']==seed+i
        require_same(row,old,mode)
        path=base/f'{seed+i}.pt'
        sha=digest(path)
        assert items[i]==[str(seed+i),str(sum(row['length'])),sha]
        q=torch.load(path,map_location='cpu',weights_only=True)
        v=validate(q,row,mode)
        if starts:
            assert starts[i]==f"CASE_MECHANICAL {mode} {seed+i} {[0]+v['y'].sum(0).tolist()}"
        proof=dict(bank=bank,record=record,log=digest(log),summary=digest(new),seed=seed+i,
                   mode=mode,data=sha,rows=len(v['x']),euler=v['euler'])
        yield old,v,proof


def joined(root,seed):
    for i,triple in enumerate(zip(*(batches(root,seed,m) for m in MODES),strict=True)):
        obj={}
        refs=[]
        for m,(old,data,proof) in zip(MODES,triple,strict=True):
            assert old==triple[0][0] and proof['seed']==seed+i
            for k in ('start','limit'):
                np.testing.assert_array_equal(data[k],triple[0][1][k])
            refs.append(proof)
            obj[m]=data
        yield old,obj,refs


def audit(root,seeds):
    data=[]
    proof=[]
    for seed in seeds:
        for old,v,cert in joined(root,seed):
            y=np.asarray(old['outcome'],bool)
            n=np.asarray(old['length'])
            c=classify(y,n)
            p,o,h=(v[m] for m in MODES)
            proof.extend(cert)
            same=(p['y']==y).all(1)&(p['n']==n)
            active=c>0
            impact=o['y'][:,1]&h['y'][:,1]
            n1=(n==1)&(c==1)
            match=np.bincount(5*c+p['code'],minlength=25).reshape(5,5)
            data.append(dict(seed=old['seed'],matrix=match.tolist(),same=int(same.sum()),fail=int(active.sum()),
                  same_failure=int((same&active).sum()),first=int(n1.sum()),both=int(impact.sum()),
                  open_only=int((o['y'][:,1]&~h['y'][:,1]).sum()),close_only=int((~o['y'][:,1]&h['y'][:,1]).sum()),
                  both_first=int((impact&n1).sum()),both_success=int((impact&~active).sum()),
                  both_fail=int((impact&active).sum()),both_policy_first=int((impact&p['y'][:,1]&(p['n']==1)).sum())))
    assert len(proof)==len(seeds)*24 and len(data)==len(seeds)*8
    assert len({p['data'] for p in proof})==len(proof)
    return dict(model=MODEL,summary=SUMMARY,collector=COLLECTOR,proof=proof,rows=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv) in (2,3)
    seeds=SEEDS if len(sys.argv)==2 else [int(sys.argv[2])]
    print(json.dumps(audit(Path(sys.argv[1]),seeds),sort_keys=True,allow_nan=False,indent=2))
