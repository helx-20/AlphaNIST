"""The independent target is always failure under the original end-of-action rule."""
from pathlib import Path
from copy import deepcopy
import json,sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from peak_refresh import ARMS,network,read,RISK,BASE,FIRST,signature,digest
from critical_coverage import groupmean,restore,top,value,predict
from peak_panel import efficiency,band,FAMILY


@torch.no_grad()
def assess(nets,x,c,unit,b,seed):
    assert set(nets)==set(ARMS) and len(x)==len(unit)==len(b)
    flags={'failure':c['y']!=0,'contact':c['contact']}
    assert np.all(flags['failure']|~flags['contact'])
    table={}
    masks={}
    for k in ARMS:
        raw=predict(nets[k],x).softmax(1)[:,1:].double().sum(1).numpy()
        score=groupmean(raw,unit)
        take=top(score,b)
        assert np.isclose(take.sum(),.1*len(x))
        masks[k]=take
        rows=[]
        for i in range(-1,5):
            u=c['task']>=0 if i<0 else c['task']==i
            rows.append(dict(task=i,n=u.sum(),places=take[u].sum(),hits={
                name:dict(total=v[u].sum(),covered=take[u&v].sum(),
                          added=np.maximum(take-masks['base'],0)[u&v].sum(),
                          removed=np.maximum(masks['base']-take,0)[u&v].sum())
                for name,v in flags.items()}))
        table[k]=dict(groups=rows,proposal=efficiency(b,score,c),turnover=np.maximum(take-masks['base'],0).sum())
    columns=[(arm,name) for arm in ('dense','joint') for name in ('failure','contact')]
    z=np.column_stack([(masks[a]-masks['base'])*flags[f] for a,f in columns])
    # The common resampler has four position labels. Rename by position and recheck differences.
    box=band(z,unit,b,seed)
    prior=box.pop('items')
    box['items']={}
    for key,(arm,name) in zip(FAMILY,columns,strict=True):
        row=table[arm]['groups'][0]['hits'][name]
        orig=table['base']['groups'][0]['hits'][name]
        assert np.isclose(row['covered']-orig['covered'],prior[key]['net'])
        assert np.isclose(row['added']-row['removed'],prior[key]['net'])
        box['items'][arm+'_'+name]=prior[key]
    return value(dict(n=len(x),table=table,paired=box))


def run(root):
    proof=BASE/'peakRefresh125.json'
    r=json.loads(proof.read_bytes())
    file=BASE/'peakAudit125formal.json'
    a=json.loads(file.read_bytes())
    assert digest(file)==r['source'] and r['script']==digest(BASE/'peak_refresh.py')
    v=root/'peak125'/('refresh'+r['version']+'.npz')
    assert r['sha']==digest(v) and r['n']==FIRST==204800 and r['steps']==100
    x,c,h=read(root,'formal',a['version'],a['gpu'])
    assert a==h and a['version']==r['version']
    old,sha=network(root,100)
    assert sha==RISK==r['prior'] and signature(old.state_dict())==r['base']
    nets={}
    with np.load(v,allow_pickle=False) as z:
        for k in ARMS:
            net=deepcopy(old)
            net.load_state_dict({a:torch.from_numpy(z[k+'.'+a]) for a in old.state_dict()})
            assert signature(net.state_dict())==r['trained'][k]
            nets[k]=net.eval()
        assert 'extra' in z.files
    test={k:v[FIRST:] for k,v in c.items()}
    main=assess(nets,x[FIRST:],test,np.arange(40960),test['task'],1254629)
    p,x,other=restore(root)
    valid=dict(task=p['task'],contact=p['code']==1,any=p['peak']>50,
               y=np.select([p['code']==0,p['code']==4],[0,2],1),n=p['frames'])
    tr=assess(nets,x,valid,p['unit'],p['bank']*5+p['task'],1254729)
    assert tr['n']==102400 and tr['paired']['units']==37530 and main['paired']['units']==40960
    assert tr['table']['base']['groups'][0]['hits']['failure']['total']==398
    return dict(primary=main,transfer=tr,fit=digest(proof),other=other,script=digest(Path(__file__)))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
