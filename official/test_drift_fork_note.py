"""Exercise all 26 contrasts on a renamed panel, then corrupt the aggregate totals."""
from copy import deepcopy
import json
from drift_fork_note import body,ROOT
from drift_fork_verify import (fields,sha,NAMES,OLD_FORMAL,identical,
                               compare,crosscheck,KEYS,PAIRS)


def corrupt(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('changed table accepted')


def test():
    file=ROOT/'trial76formal.json'
    assert sha(file)==OLD_FORMAL
    old=json.loads(file.read_bytes())
    base=fields(old)
    alt=deepcopy(old)
    a=alt['detail']
    schedules=[a['schedules'][k] for k in old['arms']]
    alt['arms']=list(NAMES)
    a['schedules']=dict(zip(NAMES,schedules,strict=True))
    keys=[old['arms'][i]+'_minus_'+('none' if j<0 else old['arms'][j]) for i,j in PAIRS]
    a['changes']={k:a['changes'][q] for k,q in zip(KEYS[:10],keys,strict=True)}
    a['offered']=73728
    a['space_shortfall']=a['offered']-a['quota']
    alt['rates']=[89.6,89.6,77.,69.]
    same=identical(a)
    x=fields(alt)
    alt['stats']=compare(base.reshape(3,96,17),x.reshape(3,96,17),same)
    crosscheck(old,alt)
    out=body(old,dict(quote=dict(a=1.1,b=1.2,rates=alt['rates'])),dict(max_gap=.0003),alt)
    assert alt['stats']['verdict']['drift_new8']==1 and '节省变少' in out and 'B 的变化' in out and 'D − C' in out
    assert out.count('|B|')==sum(1 for z in schedules[1]['by_age'] if z['n'])
    alt['stats']['scales']['raw']['drift_gap']['value']+=.002
    corrupt(crosscheck,old,alt)
    a['schedules'][NAMES[0]]['pred'][0]+=50.
    corrupt(fields,alt)
    old['detail']['changes']['new8_minus_old32']['movement'][2][1]+=1
    corrupt(fields,old)
    alt['stats']['invalid']=1
    alt['stats']['verdict']={}
    alt['stats']['critical']=None
    assert '分母无效' in body(old,dict(quote=dict(a=1.1,b=1.2,rates=alt['rates'])),dict(max_gap=.0003),alt)
    print('26 simultaneous entries, direction and overlap, renamed terms and three mismatches OK')


if __name__=='__main__':
    test()
