"""Check historical checkpoint routing without touching the new development list."""
from pathlib import Path
from five_development import ARCHIVE,ORDERS,existing,plan
from five_replay import record


if __name__=='__main__':
    r=Path('root')
    assert not set(ARCHIVE)&set(ORDERS)
    earlier=[('long',54),('history',51),('broad',53),('mean',51),('score',51),
             ('pulse',53),('sparse',53),('narrow',53)]
    assert set(ARCHIVE)==set(range(901,909))
    assert len({m for m,_ in earlier})==8
    assert not {m for m,_ in earlier}.intersection(m for names in ORDERS.values() for m in names)
    for j,(m,s) in enumerate(earlier):
        w=901+j
        assert plan(w)==('eight',['ordinary',m])
        assert existing(r,m,w)==record(r,w,8741,m)==(r/f'study{s}',f'Search{m.capitalize()}S66U1000')
        assert existing(r,'ordinary',w)==record(r,w,8741,'ordinary')==(r/'revisit53','SearchOrdinaryS66U1000')
        assert record(r,w,2454100,m)==(r/f'develop{w}'/'fiveBanks'/'2454100',m)
        assert record(r,w,2454100,'ordinary')==(r/'develop9'/'fiveBanks'/'2454100','ordinary')
    assert plan(9)[1][-1]=='bandtotal' and plan(55000)[1][0]=='plain55'
    print('ARCHIVE_FIVE_OK')
