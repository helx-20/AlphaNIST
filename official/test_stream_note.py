"""Check aggregation from paired batches, task contributions and malformed receipts."""
from contextlib import redirect_stdout
from io import StringIO
from stream_note import render,inspect,arms,CLOCK,END,FIRST,STOP,np
from stream_stats import aggregate,summarize,vector
from test_stream_stats import sample


def build(early):
    records=[]
    units=[]
    g=np.random.default_rng(24030)
    for j in range(576):
        q=sample()
        q['base'][1:]*=g.uniform(.8,1.25,3)
        q['vec'][:,1:]*=g.uniform(.8,1.3,(6,2))
        q['pred']*=g.uniform(.8,1.3,(6,2))
        units.append(q)
        records.append(dict(rng=str(j),initial=str(800+j),reference=int(q['base'][0]),new=q['denominator'],
                            counts=q['use'].sum(0).tolist(),union=6,quota=q['quota']))
    a=np.stack(list(map(vector,units))).reshape(288,2,17).sum(1)
    s=summarize(a.reshape(3,96,17),early)
    return dict(arms=arms(early),early=early,count=288,mode='formal',window=[FIRST,STOP],times=list(CLOCK),
                horizon=END,detail=aggregate(units,early),measure=a.tolist(),stats=s,records=records)


def test():
    for early in (0,16):
        z=build(early)
        buf=StringIO()
        with redirect_stdout(buf):
            render(z)
        t=buf.getvalue()
        assert ('提前加原全局' if early else '净收益全局') in t
        assert '四窗全局 减 原全局' in t
        assert 'nan' not in t and 'inf' not in t
        z['detail']['changes']['windows_minus_global']['movement'][0][3]+=1.
        try:
            inspect(z)
        except AssertionError:
            continue
        raise AssertionError('same-time reference must cancel')


if __name__=='__main__':
    test()
    print('mixed-age planned contrasts, additive components and rejection on shared source mismatch passed')
