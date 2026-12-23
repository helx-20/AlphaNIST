import json
from prior_follow import SETS,DEV,HERE,old,validation,N,digest,render,LOCK


def test():
    p=HERE/'priorTypes.json'
    assert digest(p)==DEV
    src=json.loads(p.read_bytes())
    study=old(src)
    assert [v['net'] for v in study.values()]==[44,14,19,20]
    assert study['near']['training']['cellvar']['steps']==83329944
    assert study['near']['training']['ordinary']['ess']==15650
    assert abs(study['near']['training']['cellvar']['ess']-17179)<1.
    changes=[[0,0,0,-2],[1,1,0,-1]]
    blank=dict(trials=1536,net=[0,0],change_in_failures=[[0]*4,[0]*4])
    record=dict(trials=1536,net=[2,-1],change_in_failures=changes)
    cells=dict(cells=[blank]*30+[record]+[blank]*4)
    c=dict(pp=100./N,interval=[-.1,.1])
    z=dict(pp=0.,interval=[-.1,.1])
    one=dict(by_type=[None]*6+[dict(contribution=c,rest=z)])
    two=dict(rows=[None]*30+[dict(contribution=c)]+[dict(contribution=z)]*4)
    groups={}
    for tag,ids in SETS.items():
        x=validation(ids,cells,tag,one,two)
        groups[tag]=dict(**x,training={a+str(i):study[tag]['training'][m] for i in (1,2)
                                     for a,m in [('c','ordinary'),('m','cellvar')]})
        assert x['trials']==2*1536*len(ids)
        if 30 in ids:
            assert x['net']==[2,-1]
            assert x['changes']==changes
            assert x['within_group_pp']==100./x['trials']
        else:
            assert x['net']==[0,0] and x['within_group_pp']==0.
    doc=render(dict(trials=N,dev_source=DEV,lock=LOCK,groups=groups,development=study))
    assert '组内变化' in doc and '15,650' in doc and doc.count('| 98/99 |')==4
    assert all(s.count('|')==8 for s in doc.splitlines() if s.startswith('|'))
    record['net'][0]=3
    try:
        validation(SETS['near'],cells,'near',one,two)
    except AssertionError:
        pass
    else:
        raise AssertionError('inconsistent terminal causes')


if __name__=='__main__':
    test()
    print('PRIOR_FOLLOW_OK')
