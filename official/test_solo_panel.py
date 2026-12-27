"""Exercise the zero-copy witness, including a feedback target mismatch."""
from copy import deepcopy
import json
from pathlib import Path
from solo_panel import receipt,check_rank,tag,ORDER


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise RuntimeError('accepted invalid evidence')


def witness():
    # Use published paired data for the stream and feedback, synthesize zero allocation.
    from solo_source import HERE
    r=json.loads((HERE/'RenewAimstepS74U36.json').read_bytes())
    b=json.loads((HERE/'redoPoint73.json').read_bytes())['training'][tag('baseredo',73)]
    m='solostep'
    r['stem']='RenewSolostepS74U36'
    for w,p in zip(r['ranks'],r['pairing'],strict=True):
        q=w['branches']
        q.update(potential=q['copies'],copies=0,skipped=0,empty=q['decisions'],cross_task=0,by_task=[0]*5)
        for k in ('second','original'):
            q[k].update(steps=0,steps_past_block=0)
        for k in ('count','paired','crossed','exits','active','src_end','dst_end','both','matched'):
            p[k]=0
        p['contrast']['tag']=m
        for v in p['contrast']['groups'].values():
            v.update(dict.fromkeys(v,0))
    return r,b


if __name__=='__main__':
    assert len(set(tag(m,a) for m,a in ORDER))==24
    r,b=witness()
    assert receipt(r,'solostep',36,b)['potential']>0
    cases=(('ranks',0,'branches','copies'),('ranks',1,'branches','skipped'),
           ('pairing',1,'count'),('pairing',0,'matched'),('pairing',0,'contrast','groups','32','pairs'),
           ('pairing',1,'advice','sums','residual2'),('pairing',0,'crossed'),
           ('model','optimizer_steps'),('total','steps'),('entropy_off',),('age',))
    for path in cases:
        v=top=deepcopy(r)
        for k in path[:-1]:
            v=v[k]
        v[path[-1]]+=1
        reject(receipt,top,'solostep',36,b)
    p=deepcopy(r['pairing'][0])
    p['contrast']['tag']='solozero'
    args=r['ranks'][0],p,'solozero',0,r['ticks'],b['parent']
    reject(check_rank,*args)
    s=p['advice']['sums']
    s['residual2']=s['d2']
    assert check_rank(*args)['copies']==0
    print('solo paired panel witness, rejection cases and zero-target identity OK')
