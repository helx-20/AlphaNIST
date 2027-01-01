"""Recount selected complete five-bank results, grouping simultaneous safety events first."""
import sys,json,hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
GROUPS={'wpickPoint85':['s84plain84','b86wpick85'],
        'pickRepeatPoint85':['ypwn85','yprn85','ypws85'],
        'pickRepeatPoint86':['ypwn86'],
        'plateauFull85':['close85','moreplain69'],
        'apexGridCheck97':['j797raw92','j797four92','j797five92','u797stepwise92'],
        'pickEndSix92':['xea92'],'pickEndPoint92':['q92stepwise92']}
SEEDS=[8741,2454000,2454100,2454200,2454300]
PAIR=[('ypwn85','ypws85'),('j797raw92','j797five92'),
      ('u797stepwise92','xea92'),('j797four92','j797five92'),('u797stepwise92','j797five92')]
def ref(raw):return hashlib.sha256(raw).hexdigest()


def same_actor(root):
    import torch
    import apex_scale,pick_end_scale
    x=[]
    for module,k in [(apex_scale,'u797stepwise92'),(pick_end_scale,'xea92')]:
        path=module.endpoint(root,k)
        data=torch.load(path,map_location='cpu',weights_only=True)
        diag=data['diagnostic']
        assert diag['key']==k and diag['multiplier']==.6
        x.append((data['actor_state_dict'],diag['source'],ref(path.read_bytes())))
    u,v=x[0][0],x[1][0]
    assert x[0][1]==x[1][1] and list(u)==list(v)
    assert all(torch.equal(u[k],v[k]) and u[k].dtype==v[k].dtype for k in u)
    return dict(source=x[0][1],files=[p[2] for p in x],tensors=len(u),size=sum(t.numel() for t in u.values()))


def count(rows):
    flags=np.array([t['outcome'] for t in rows])
    assert flags.shape==(8,2560,5) and np.isin(flags,[0,1]).all()
    safety=flags[:,:,:3].any(2)
    ok=~safety&(flags[:,:,3]==1)
    pure=~safety&~ok
    length=np.array([t['length'] for t in rows])
    assert (flags[:,:,4][pure]==1).all() and (length[pure]==375).all()
    force=flags[:,:,1].astype(bool)
    sums=np.stack([ok,force,safety&~force,pure],axis=2).reshape(8,5,512,4).sum((0,2))
    assert (sums.sum(1)==4096).all()
    return ok,sums


def recount(root):
    result={}
    per_bank={}
    hashes={}
    initial={}
    common=None
    for group,keys in GROUPS.items():
        path=HERE/(group+'.json')
        doc=json.loads(path.read_bytes())
        hashes[path.name]=ref(path.read_bytes())
        assert (doc['slots'],doc['trials'])==(37530,102400) and len(doc['records'])==5
        assert [b['seed'] for b in doc['records']]==SEEDS
        if common is None:common=doc['tasks']
        assert common==doc['tasks']
        for k in keys:
            details=[];gpu=[];success=[]
            for i,(seed,b) in enumerate(zip(SEEDS,doc['records'])):
                n=b.get('files',{}).get(k,k)
                assert n.isalnum()
                r=b['models'][k]
                original=(root/'fiveBanks'/str(seed)/(n+'.json')).read_bytes()
                assert ref(original)==r['record']
                obj=json.loads(original)
                assert obj['bank']==b['bank'] and (obj['horizon_steps'],obj['quick_per_task'])==(375,4096)
                rows=obj['trials']
                for j,t in enumerate(rows):
                    assert t['sha']==r['sha'] and t['initial']==b['initial'][j] and t['seed']==seed+j
                    assert t['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
                    assert t['factor']==.9 and not t['excluded'] and t['lane']==list(range(2560))
                    ix=t['initial'],t['task'],t['slots'],t['names']
                    assert initial.setdefault((i,j),ix)==ix
                ok,sums=count(rows)
                assert sums[:,0].tolist()==r['by_task'] and sums[:,3].tolist()==r['timeout']
                assert (sums[:,1]+sums[:,2]).tolist()==r['safety']
                details.append(sums)
                gpu.append(b['logs'][k]['gpu'])
                success.append(ok)
            per_bank[k]=np.stack(success)
            total=np.stack(details).sum(0)
            assert total.sum()==102400 and total[:,0].sum()==doc['totals'][k]['success']
            result[k]=dict(whole=total.sum(0).tolist(),by_task=total.tolist(),gpu=gpu,source=group)
    cross={}
    for a,b in PAIR:
        x,y=per_bank[a],per_bank[b]
        ww=np.stack([(~x&y).sum((1,2)),(x&~y).sum((1,2))],axis=1)
        assert ww[:,0].sum()-ww[:,1].sum()==y.sum()-x.sum()
        cross[a+'_'+b]=ww.tolist()
    actor=same_actor(root)
    p=json.loads((HERE/'apexGridCheck97.json').read_text())
    q=json.loads((HERE/'pickEndSix92.json').read_text())
    assert actor['source']==p['records'][0]['models']['j797raw92']['sha']
    assert actor['files']==[p['records'][0]['models']['u797stepwise92']['sha'],q['records'][0]['models']['xea92']['sha']]
    return dict(files=hashes,trials=102400,slots=37530,tasks=common,rows=result,pairs=cross,actor=actor)


if __name__=='__main__':
    print(json.dumps(recount(Path(sys.argv[1])),indent=2))
