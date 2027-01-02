"""Validate the development lock and the complete unfiltered confirmation and test panels."""
import sys,json
from pathlib import Path

import numpy as np

from bridge_rules import (STAGE,DEV,CONFIRM,TEST,ORIGINAL,RISK,RATES,source,digest,location)
from bridge_read import load_verified
from bridge_gate import paired,choose,levels
from bridge_stats import CODES,groups,combined,reach


def dev(root,name):
    folder=root/STAGE
    lock,grid=folder/('lock-'+name+'.json'),folder/'grid.json'
    d,g=json.loads(lock.read_bytes()),json.loads(grid.read_bytes())
    assert d['grid']==digest(grid) and source(root,name)==d['model']
    assert d['dev']==g['dev']==list(DEV) and g['old']==ORIGINAL and g['risk']==RISK
    def read(name,code,cards):
        return [load_verified(root,name,code,seed,card) for seed,card in zip(DEV,cards,strict=True)]
    gridbase=read('base','old',g['cards'])
    assert g['results']==[row for row,_ in gridbase]
    for k,v in levels(np.concatenate([x['scores'] for _,x in gridbase])).items():
        assert g[k]==v
    assert d['winner']<len(RATES) and d['level']==g['levels'][d['winner']]
    assert len(d['rows'])==len(RATES)+2
    base=read('base','old',d['cards'])
    cols=[]
    for i,row in enumerate(d['rows']):
        key=([f'p{i}' for i in range(len(RATES))]+['new','old'])[i]
        values=read(name,key,d['cards']) if key!='old' else base
        rows=[r for r,_ in values]
        saved,lost=np.sum([paired(a,b) for a,b in zip(base,values,strict=True)],axis=0).tolist()
        assert row['code']==key and row['level']==(g['levels']+[-1.,1.])[i]
        assert row['saved']==saved and row['lost']==lost and row['results']==rows
        assert row['success']==sum(b['counts'][0] for b in rows)
        assert all(row[k]==sum(b[k] for b in rows) for k in ('actions','new'))
        cols.append({**{k:v for k,v in row.items() if k!='results'},'evidence':[r['sha'] for r in rows]})
    win,best=choose(d['rows'])
    assert d['winner']==win and d['including_endpoints']==d['rows'][best]['code']
    return dict(name=name,model=d['model']['sha'],old=ORIGINAL,risk=RISK,
                dev=list(DEV),winner=win,including_endpoints=d['including_endpoints'],level=d['level'],
                grid=d['grid'],lock=digest(lock),rows=cols,cards=d['cards'],rates=g['rates'],exposure=g['realized'])


def paper(root,name,cards):
    lock=dev(root,name)
    assert len(cards)==7
    parts,records,reachability={},{},{}
    assert set(DEV).isdisjoint(CONFIRM+TEST) and set(CONFIRM).isdisjoint(TEST)
    for k,seeds,devices in [('confirm',CONFIRM,cards[:2]),('test',TEST,cards[2:])]:
        raw={c:[] for c in CODES}
        slots,flagged,used=[],[],[]
        records[k]={c:[] for c in CODES}
        for seed,card in zip(seeds,devices,strict=True):
            a=load_verified(root,'base','old',seed,card)
            r=location(root,'base','old',seed,card)/'trials.json'
            lengths=np.concatenate([z['length'] for z in json.loads(r.read_bytes())['trials']])
            assert lengths.shape==(20480,) and int(lengths.sum())==len(a[1]['scores'])
            starts=np.r_[0,lengths.cumsum()[:-1]]
            flagged.append(np.maximum.reduceat(a[1]['scores'],starts)>lock['level'])
            slots.append(a[1]['slots'])
            for c in CODES:
                b=a if c=='old' else load_verified(root,name,c,seed,card)
                paired(a,b)
                if c=='high':
                    used.append(b[1]['new']>0)
                    assert b[0]['spec']['level']==lock['level']
                if c!='old':
                    assert b[0]['spec']['lock']==lock['lock']
                records[k][c].append(b[0])
                raw[c].append(b[1]['y'])
        v={c:groups(np.stack(data)) for c,data in raw.items()}
        parts[k]=(v,groups(np.stack(slots)))
        reachability[k]=reach(v['old'],v['high'],groups(np.stack(flagged)),groups(np.stack(used)))
    for c in CODES:
        ds=records['confirm'][c]+records['test'][c]
        assert all(r['scales']==ds[0]['scales'] for r in ds)
    assert records['test']['new'][0]['scales']==records['test']['high'][0]['scales']
    return dict(**lock,records=records,reach=reachability,**combined(parts))


if __name__=='__main__':
    record=paper(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
    print(json.dumps(record,sort_keys=True,allow_nan=False,indent=2))
