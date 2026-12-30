"""Couple first failures, full short outcomes and the unchanged acceptance tests."""
import sys,json
from pathlib import Path
import numpy as np
from case_card import value
from case_pads import digest
from nudge_design import VAR,TARGET,TRAIN


def summarize(n,g):
    assert g['row']==n['row']
    y=np.array(n['mask'])
    t=np.array(n['steps'])
    gate=np.asarray(g['mask'])
    assert len(y)==16 and t.shape==y.shape and gate.shape==(8,) and gate.dtype==np.bool_
    assert (y&33==0).all() and t.min()>=1 and t.max()<=24
    safe=(y&14)==0
    done=(y&16)!=0
    assert np.all((safe&~done)<=(t==24))
    assert safe.sum()==n['safe'] and (safe&done).sum()==n['success']
    assert np.sum(safe&np.tile(gate,2))==g['ok_and_safe']
    assert gate.sum()==g['all_ok'] and n['first_force']==np.sum(((y&4)!=0)&(t==1))
    first=((~safe)&(t==1))
    return dict(safe=int(safe.sum()),won=int((safe&done).sum()),first=int(first.sum()),last=int((~safe&~first).sum()),
        opened=int(safe[:8].sum()),closed=int(safe[8:].sum()),gate=int(gate.sum()),force=n['force'],
        oob=n['oob'],speed=n['speed'],touch=np.asarray(n['depth_mm']).max(),newtons=n['step1_N'],
        displacement=n['displacement_mm'],steps=t.max())


def member(panel,gates):
    assert len(panel)==len(gates)==len(VAR)==32
    result=[summarize(n,g) for n,g in zip(panel,gates,strict=True)]
    assert all(j==n['row'] for j,n in enumerate(panel))
    def which(k,ok):
        return [j for j,v in enumerate(result) if 0<j<31 and v[k]==16 and (not ok or v['gate']==8)]
    def changed(t):
        return sum(x!=y for x,y in zip(panel[0][t],panel[-1][t],strict=True))
    return dict(data=result,safe=which('safe',False),ok=which('won',False),safe_valid=which('safe',True),
                ok_valid=which('won',True),different=changed('mask'),length_diff=changed('steps'))


def aggregate(folder):
    nf=folder/'nudge120formal.json'
    gf=folder/'static120formal.json'
    nd,ga=[json.loads(f.read_bytes()) for f in (nf,gf)]
    assert nd['proof']['phase']==ga['proof']['phase']=='formal'
    assert ga['proof']['nd']==digest(nf) and nd['shifts']==[list(v) for v in VAR]
    assert nd['modes']==['open','close'] and nd['repeats']==8 and nd['main']==list(TARGET+TRAIN)
    assert nd['cases'].keys()==ga['rows'].keys() and len(nd['cases'])==50
    info={k:member(v['rows'],ga['rows'][k]) for k,v in nd['cases'].items()}
    cases=[k for k in info if not k.startswith('C')]
    ctrls=['C'+k for k in cases]
    assert sorted(cases+ctrls)==sorted(info)
    report={}
    for k in cases:
        v=info[k]
        c=info['C'+k]
        assert all(nd['cases'][k][t]==nd['cases']['C'+k][t] for t in ('task','tag'))
        stable0=all(c['data'][j]['safe']==16 for j in [0,31])
        bad=[j for j in range(1,31) if c['data'][j]['safe']<16]
        out={}
        for key in ['safe','ok','safe_valid','ok_valid']:
            ids=v[key]
            before=any(v['data'][j]['safe']>0 for j in [0,31])
            out[key]=dict(n=len(ids),first=ids[0] if ids else None,any_before=before,
                shared=[j for j in ids if stable0 and j not in bad and c['data'][j]['gate']==8])
        report[k]=dict(base=v['data'][0],again=v['data'][-1],ctl_base=c['data'][0],ctl_again=c['data'][-1],
            matched_safe=stable0,new_bad=bad if stable0 else [],gate_bad=[j for j in bad if c['data'][j]['gate']==8] if stable0 else [],
            outcomes=out)
    assert sum(v['different'] for v in info.values())==nd['repeat_mask_diffs']
    assert sum(v['length_diff'] for v in info.values())==nd['repeat_step_diffs']
    cohorts={}
    for key,ids in [('force_test',TARGET[:2]),('gear_train',TRAIN),('all',cases),('controls',ctrls)]:
        rows=[]
        for j in range(len(VAR)):
            r=[info[k]['data'][j] for k in ids]
            rows.append(dict(valid=sum(t['gate']==8 for t in r),safe=sum(t['safe']==16 for t in r),
                 won=sum(t['won']==16 for t in r),wins=sum(t['won'] for t in r),
                 safe_valid=sum(t['safe']==16 and t['gate']==8 for t in r),
                 ok_valid=sum(t['won']==16 and t['gate']==8 for t in r)))
        cohorts[key]=dict(names=ids,rows=rows)
    return value(dict(sources=[digest(nf),digest(gf)],cases=info,paired=report,cohorts=cohorts,shifts=VAR))


if __name__=='__main__':
    a=aggregate(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(a,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for k,v in a['paired'].items():
        print(k,v['base']['safe'],v['again']['safe'],*[s['first'] for s in v['outcomes'].values()],len(v['new_bad']))
