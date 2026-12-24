"""Check optimizer counts and reject parents from the wrong run, stage, seed or timing."""
from reach_parent import phase,validate,preceding,EVEN_CODE,RISK_CODE,UNIFORM,FLAT_RATIO,BANK,METHODS


def fake(m,k):
    cfg=phase(k)
    s=cfg['first']-2
    flat=m=='flatplain'
    e=dict(age=cfg['age'],steps=cfg['steps'],count=cfg['count'],job=f'Search{m.capitalize()}S{s}U{preceding(m,k)}',
           code=EVEN_CODE if flat else RISK_CODE,seeds=[s,s+1],source=m,bank=BANK,entropy_on=4000,entropy_off=0,
           records=['a'*64,'b'*64],lr=.00015,table=UNIFORM if flat else 'c'*64,ratio=FLAT_RATIO if flat else 'd'*64)
    e.update({key:str(i)*64 for i,key in enumerate(['actor','previous','prefix','audit','pilot'])})
    if not flat:
        e.update(at=128000,risk='5'*64,model='6'*64,scores='7'*64)
    return e


def test():
    assert phase(68)==dict(age=68000,first=72,steps=1360020,count=12320899072,offset=448000)
    for m in METHODS:
        for k in (72,76,80):
            r=fake(m,k)
            correct=4000 if k>=76 and m!='flatplain' else 5000
            assert r['job'].endswith(f'U{correct}') and validate(r)==phase(k)
            wrong=r['job'].rsplit('U',1)[0]+f'U{9000-correct}'
            try:
                validate(dict(r,job=wrong))
            except AssertionError:
                pass
            else:
                raise AssertionError('mixed segment')
        e=fake(m,68)
        assert validate(e)==phase(68)
        for patch in (dict(age=69000),dict(steps=1280020),dict(count=11272323072),
                      dict(entropy_off=1000),dict(seeds=[68,69]),dict(code='a'*40),
                      dict(previous=e['actor']),dict(records=['b'*64]*2),dict(at=192000),
                      dict(job='SearchFrequentplainS70U5000'),dict(arm='bad',bank='0'*64)):
            try:
                validate(dict(e,**patch))
            except AssertionError:
                pass
            else:
                raise AssertionError((m,patch))


if __name__=='__main__':
    test()
    print('Parent state and wrong-stage tests passed')
