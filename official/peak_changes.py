"""Post hoc mechanism checks with training, evaluation and selection criteria held fixed."""
from copy import deepcopy
from pathlib import Path
import sys,json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from peak_refresh import ARMS,network,read,RISK,BASE,FIRST,signature,digest
from critical_coverage import restore,value,predict
from peak_swaps import codes,stats,classify

ORIGINAL='2c1cb565b3f1d6afe3b06e059f87dff056ba31deef5da17028780a4b722f06fd'


@torch.no_grad()
def panel(x,c,unit,b,nets,extra,saved,seed):
    st={k:predict(nets[k],x).softmax(1)[:,1:].double().sum(1).numpy() for k in ARMS}
    net=nets['joint']
    a=[]
    for v in x.split(8192):
        h=net.layers[:4](((v-net.mu)/net.sd).clamp(-10.,10.))
        a.append((h@extra[:-1]+extra[-1]).sigmoid())
    aux=torch.cat(a).double().numpy()
    assert aux.shape==st['joint'].shape
    st['mix']=st['joint']+(1-st['joint'])*aux
    st['aux']=aux
    d=stats(st,c,unit,b,seed)
    for k in ARMS:
        f=saved['table'][k]
        for m in ('contact','failure'):
            z=f['groups'][0]['hits'][m]
            np.testing.assert_allclose([z['total'],z['covered']],[d['totals'][m],d['methods'][k]['table'][m]])
            if k=='base':
                continue
            np.testing.assert_allclose(d['intervals'][k+'_base_'+m]['diff'],saved['paired']['items'][k+'_'+m]['net'],atol=1.e-10)
            y=d['swaps'][k+'_base']
            assert np.isclose(y[0]['enter']['n'],f['turnover'])
            for row,u in zip(f['groups'],y,strict=True):
                np.testing.assert_allclose([row['hits'][m][a] for a in ('added','removed')],
                                           [u[j][m] for j in ('enter','leave')],atol=1.e-10)
    return d


def run(root):
    file=BASE/'peakRefreshCheck125.json'
    assert digest(file)==ORIGINAL
    old=json.loads(file.read_bytes())
    assert digest(BASE/'peak_refresh_check.py')==old['script']
    file=BASE/'peakRefresh125.json'
    assert digest(file)==old['fit']
    r=json.loads(file.read_bytes())
    p=BASE/'peakAudit125formal.json'
    assert digest(p)==r['source'] and digest(BASE/'peak_refresh.py')==r['script']
    a=json.loads(p.read_bytes())
    v=root/'peak125'/('refresh'+r['version']+'.npz')
    assert r['sha']==digest(v) and r['n']==FIRST==204800 and r['steps']==100
    x,c,h=read(root,'formal',a['version'],a['gpu'])
    assert a==h and a['version']==r['version']
    start,sha=network(root,100)
    assert sha==RISK==r['prior'] and signature(start.state_dict())==r['base']
    nets={}
    with np.load(v,allow_pickle=False) as z:
        for k in ARMS:
            net=deepcopy(start)
            net.load_state_dict({a:torch.from_numpy(z[k+'.'+a]) for a in start.state_dict()})
            assert signature(net.state_dict())==r['trained'][k]
            nets[k]=net.eval()
        e=torch.from_numpy(z['extra'])
        assert e.shape==(257,) and e.isfinite().all()
    train=classify(codes(c)[:FIRST].sum(0))
    test={k:z[FIRST:] for k,z in c.items()}
    u=panel(x[FIRST:],test,np.arange(40960),test['task'],nets,e,old['primary'],126001)
    p,x,other=restore(root)
    assert old['other']==other
    valid=dict(task=p['task'],contact=p['code']==1,any=p['peak']>50,
               y=np.select([p['code']==0,p['code']==4],[0,2],1))
    t=panel(x,valid,p['unit'],p['bank']*5+p['task'],nets,e,old['transfer'],126002)
    assert u['meta']['units']==40960 and t['meta']['units']==37530
    return value(dict(primary=u,transfer=t,fit=train,source=ORIGINAL,weights=digest(v),
                      script=digest(Path(__file__)),lib=digest(BASE/'peak_swaps.py'),resample=digest(BASE/'rapid_stats.py')))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
