"""Rebuild both-scope estimates independently and detect attribution and evidence edits."""
import contextlib,copy,io,json,sys
from pathlib import Path
import numpy as np
from twin_note import verify_twin,run,show,CODE,POLICY,MODEL
from twin_report import bands
from twin_stats import infer


def test():
    rng=np.random.default_rng(672)
    measure=rng.uniform(500.,2200.,(288,17))
    measure[:,1]*=43
    measure[:,2:4]*=4000
    measure[:,5]*=2
    measure[:,6:8]*=60
    gram=rng.normal(size=(288,2,4,10))
    gram[:,:,0]+=gram[:,:,1:].sum(2)*.25
    g=gram@gram.swapaxes(-1,-2)
    g=.5*(g+g.swapaxes(-1,-2))
    a=dict(count=288,policy=POLICY,version=CODE,arms=['half'],measure=measure.tolist(),records=[dict(counts=[20])]*576)
    m=np.zeros((288,5,6))
    m[:,:,0]=[40,90,60,20,2]
    n=np.tile([40,100,72],(288,1))
    st=infer(measure,g)
    t=dict(policy=POLICY,code=CODE,refit=MODEL,pilot=False,sigma=[.5]*8,proofs=[],max_error=None,
           trial='9'*64,counts=n.tolist(),parts=n[96:].sum(0).tolist(),moments=m.tolist(),grams=g.tolist(),
           bands=bands(m[96:].sum(0)),stats=st)
    t=json.loads(json.dumps(t,allow_nan=False))
    verify_twin(t,a,False)
    with contextlib.redirect_stdout(io.StringIO()) as f:
        show(t)
    assert '原始' in f.getvalue() and '未定义' in f.getvalue()
    changes=[lambda x:x.update(policy='x'),lambda x:x['counts'][10].__setitem__(0,41),
             lambda x:x['moments'][255][1].__setitem__(0,800),
             lambda x:x['grams'][0][0][1].__setitem__(2,9),
             lambda x:x['bands'][2].update(product=-.1),
             lambda x:x['stats']['fit']['beta'][1].__setitem__(0,1.),
             lambda x:x['stats']['scales']['raw']['details']['joint'].update(value=4.)]
    for change in changes:
        w=copy.deepcopy(t)
        change(w)
        try:
            verify_twin(w,a,False)
        except AssertionError:
            continue
        raise AssertionError('altered entry passed')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        run(Path(sys.argv[1]),True)
    print('TWIN_NOTE_OK: paired table and seven invalid summaries')
