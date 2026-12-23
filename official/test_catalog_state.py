"""Reject incomplete history updates, mismatched smoke-test fingerprints and changed intervals."""
from catalog_state import trace,ident,history,TRAIN,SIM,METHODS,FLAT,RISK,MATERIAL,INITIAL,OFFICIAL,DIVISOR,schedule
from catalog_transfer import members
from test_pool_publish import sample


def fixture(method):
    suffix='tree' if DIVISOR[method] else 'plain'
    prefix=sample('pool'+suffix).decode()
    stamp,n,arm=ident(method,54036)
    header=f'HOST_RUN {stamp} 0 1 {SIM} {TRAIN}\n'
    prefix=prefix.replace('SearchPool'+suffix,'Search'+method.capitalize()).replace(
        'FIVE_OFFICIAL reward','FIVE_OFFICIAL success_reward weight=25.0').replace(
        'CONTINUE start','CONTINUE /parent/model_54000.pt')
    pilot=dict(stem=stamp,updates=36,arm=arm,start=OFFICIAL,solver_faults=0,
               history=dict(method=method,denominator=DIVISOR[method]),ranks=[],
               reference=dict(table=FLAT if method=='flatplain' else RISK))
    rows=[]
    for i,s in enumerate((66,67)):
        first=INITIAL[i] if method!='flatplain' else str(i)*64
        prefix=prefix.replace(INITIAL[i],first).replace(RISK,pilot['reference']['table'])
        pilot['ranks'].append(dict(seed=s,material=MATERIAL,initial=first,error=0.))
        ticks=schedule(method,n)
        rows.append(' '.join(map(str,['HISTORY_START',s,method,28800,DIVISOR[method],*ticks])))
        offsets=[]
        for t in ticks:
            offsets.append(5000+i+t)
            rows.append(f'HISTORY_READY {s} {t} {offsets[-1]} {RISK} 0.125')
        rows.append(' '.join(map(str,['HISTORY_END',s,MATERIAL,*offsets])))
    return (header+prefix.replace('STAGED ', '\n'.join(rows)+'\nSTAGED ')).encode(),pilot


def check():
    for name in METHODS:
        raw,p=fixture(name)
        x=trace(raw,name,54036,p)
        assert x['entropy_off']==12 and x['divisor']==DIVISOR[name]
        assert len(x['history'])==(0 if name=='flatplain' else 2)
        assert members(54036)[1]=='model_54036.pt'
        tests=[(b'HISTORY_START 66',b'HISTORY_START 67'),(TRAIN.encode(),b'x'),
               (b'HISTORY_END 66',b'OMIT 66'),(b'0.006 0.01',b'0.000 0.01'),
               (p['ranks'][0]['initial'].encode(),b'abc'),(b'67 25 0.0 ',b'67 25 0.006 ')]
        if name!='flatplain':
            tests.extend([(b'HISTORY_READY 66 512 ',b'HISTORY_READY 66 513 '),(b'0.125',b'0.25')])
        for old,new in tests:
            assert old in raw
            try:
                trace(raw.replace(old,new,1),name,54036,p)
            except (ValueError,AssertionError):
                continue
            raise AssertionError(old)
    lines=[]
    for s in (66,67):
        ticks=schedule('histlight',5000)
        lines.append(' '.join(map(str,['HISTORY_START',s,'histlight',28800,200,*ticks])))
        for t in ticks[:10]:
            lines.append(f'HISTORY_READY {s} {t} {5000+t} {RISK} 0.09')
    assert len(history(lines,'histlight',5000,32000))==10
    print('PASS catalog milestone seals')


if __name__=='__main__':
    check()
