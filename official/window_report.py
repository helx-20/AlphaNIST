"""Audit matched 100-update windows and charge every training step."""
from ast import literal_eval
from pathlib import Path
import json
import sys


def report(log,mode,stable=False,details=False,*,joint_updates=None):
    updates,lanes=(2000,4096) if stable else (1000,8192)
    if joint_updates is not None:
        assert joint_updates in (1000,2000) and not stable and mode=='tree'
        updates=joint_updates
    split_count=None
    windows={}
    probes={}
    final=False
    start=set()
    for line in log.read_text().splitlines():
        if joint_updates and line.startswith('JOINT_COUNTS ') and int(line.split()[1])==updates*32:
            split_count=sum(literal_eval(line.split(' ',2)[2].split(']')[0]+']'))
        if joint_updates and line.startswith('SPLIT_FINAL '):
            if int(line.split()[1])==updates*32:
                assert split_count==int(line.split()[2])
            continue
        if line.startswith('SPLIT_FINAL '):
            assert mode in ('split','tree') and int(line.split()[1])==updates*32
            split_count=int(line.split()[2])
        if line.startswith('RISK_START '):
            _,arm,seed,sha,n,mean,peak=line.split()
            assert mode==arm and int(n)==8192
            probes[int(seed)]=dict(sha=sha,mean=float(mean),peak=float(peak))
        if line.startswith('CONTINUE '):
            start.add(int(Path(line.split()[1]).stem.split('_')[-1]))
        if line.startswith('VERIFIED ') and len(start)==1 and f'/model_{min(start)+updates}.pt {updates*32} ' in line:
            final=True
        if line.startswith(('RISK_WINDOW ','RISK_SUPPORT ','RISK_DRAWS ','FIVE_WINDOW ')):
            key,t,data=line.split(' ',2)
            if joint_updates and int(t)>updates*32:
                continue
            row=windows.setdefault(int(t),{})
            assert key not in row
            row[key]=literal_eval(data)
    assert len(start)==1 and min(start)>=47000 and min(start)%1000==0
    seed=54+2*((min(start)-47000)//1000)
    if stable:
        assert start=={53000}
    assert final and sorted(probes)==([seed] if stable else [seed,seed+1])
    assert sorted(windows)==list(range(3200,updates*32+1,3200))
    rows=[]
    for t,x in sorted(windows.items()):
        raw=x['FIVE_WINDOW']
        out,inside=x['RISK_SUPPORT']
        risk=x['RISK_WINDOW']
        assert ('RISK_DRAWS' in x)==(mode in ('guided','split','tree'))
        draws=x.get('RISK_DRAWS',[[int(5*r[0]),int(5*(r[1]-r[2]))] for r in raw])
        assert sum(r[0] for r in raw)==lanes*3200 and sum(r[0] for r in draws)==lanes*3200*5
        tasks=[]
        for a,b,l,h,d in zip(raw,risk,out,inside,draws,strict=True):
            assert a[0]==b['steps']==l[0]+h[0] and a[1]-a[2]==b['failed']==l[2]+h[2]
            assert a[1]==b['done']==l[1]+h[1]
            if mode=='control':
                assert b['weighted_failed']==b['failed'] and b['weighted_steps']==b['steps']
            tasks.append(dict(steps=int(a[0]),done=int(a[1]),failed=int(b['failed']),
                              weighted_failed=b['weighted_failed'],weighted_steps=b['weighted_steps'],
                              weight_sq=b['weighted_steps']**2/b['step_ess'] if b['steps'] else 0.,
                              outside=l,inside=h,draws=d))
        assert len(tasks)==5
        rows.append(tasks)
    def pooled(data):
        counts={k:sum(r[k] for r in data) for k in ('steps','done','failed','weighted_failed','weighted_steps')}
        counts['raw10k']=10000*counts['failed']/counts['steps']
        counts['normalized10k']=10000*counts['weighted_failed']/counts['weighted_steps']
        counts['failed_terminal_appearances']=sum(r['draws'][1] for r in data)
        for group in ('outside','inside'):
            counts[group+'10k']=10000*sum(r[group][2] for r in data)/sum(r[group][0] for r in data)
        if stable or details:
            # Recover sum(w^2) before pooling, without averaging ESS ratios.
            counts['relative_step_ess']=counts['weighted_steps']**2/(counts['steps']*sum(r['weight_sq'] for r in data))
            assert 0<counts['relative_step_ess']<=1+1e-10
        return counts
    extra={}
    if stable or details:
        extra['nongear']=pooled([r for window in rows for r in window[1:]])
        if mode in ('split','tree'):
            assert split_count and split_count>0
            extra['splits']=split_count
    return dict(**extra,probes=probes,all=pooled(sum(rows,[])),tasks=[pooled(v) for v in zip(*rows)],
                windows=[pooled(v) for v in rows])


if __name__=='__main__':
    if sys.argv[1]=='--stable':
        assert len(sys.argv) in (4,5)
        results={arm:report(Path(log),arm,True) for arm,log in zip(('guided','split','control'),sys.argv[2:])}
        assert len({v['probes'][66]['sha'] for v in results.values()})==1
        print(json.dumps(results,indent=2,allow_nan=False))
        sys.exit()
    assert len(sys.argv) in (2,3)
    print(json.dumps({mode:report(Path(file),mode) for mode,file in zip(('guided','control'),sys.argv[1:])},
                     indent=2,allow_nan=False))
