"""Check the review sheets against official and replay rows. Release only anonymized classifications."""
from pathlib import Path
import numpy as np
import sys,json
from collections import Counter
from case_card import value
from case_original import digest
HERE=Path(__file__).resolve().parent


def group(rows):
    exact=[q for q in rows if q['exact']]
    return dict(n=len(rows),slots=len({r['anon'] for r in rows}),witness=np.bincount([r['witness'] for r in rows],minlength=5),
        repeat=np.bincount([r['tape']['code'] for r in rows],minlength=5),hit=len(exact),
        ready=sum(q['ready'] for q in rows),geom=sum(q['flags'][3] for q in rows),
        one=sum(q['opened']['flags'][1]^q['closed']['flags'][1] for q in rows),
        two=sum(q['opened']['flags'][1] and q['closed']['flags'][1] for q in rows),
        native_won=sum(q['original_noise'][0]==0 for q in rows),
        other_lanes=sum(q['other_won']>0 for q in rows),any_won=sum(q['other_won_same_attempt']>0 for q in rows))


def align(t):
    return t['rad']<2.5 and t['tilt']<25.


def evidence(rows):
    exact=[q for q in rows if q['exact']]
    def pos(q):
        prev=q['tape']['prev']
        return align(prev) if prev is not None else (q['pose_mm'][0]<2.5 and q['pose_mm'][2]<25.)
    def term(q):
        return int(pos(q))*2+int(align(q['tape']['end']))
    keep=[r for r in exact if r['code']==1]
    limits=[(1,1),(2,8),(9,32),(33,375)]
    hit=[r for r in exact if r['code']==2]
    timeout=[r for r in exact if r['code']==4]
    return dict(contact=[dict(stages=[l,u],xy_tilt=np.bincount([term(q) for q in keep if l<=q['length']<=u],
                              minlength=4),over_5_before=sum(l<=q['length']<=u and q['tape']['first5']<q['length']
                              for q in keep)) for l,u in limits],
                crossed=dict(Counter(' '.join(r['tape']['border']) for r in hit)),
                timeout_bins=list(np.histogram([q['tape']['min_goal'] for q in timeout],bins=[1,2,5,10,50,1000])[0]))


def audit(file):
    d=json.loads(file.read_bytes())
    rows=d['items']
    orig=json.loads((HERE/'caseOriginal119.json').read_bytes())
    replay=json.loads((HERE/'caseReview119.json').read_bytes())
    assert d['proof']==orig['records'] and d['replay']==replay['proof']
    assert [q['number'] for q in rows]==list(range(1,397))
    rx=replay['rows']
    A=np.sum([r['matrix'] for r in rx],axis=0)
    assert A.shape==(5,5) and A.sum()==102400
    B=np.zeros((4,5),int)
    for r in rows:
        t=r['tape']
        B[r['code']-1,t['code']]+=1
        assert r['exact']==(r['length']==t['length'] and r['flags']==t['flags'])
        if r['exact']:
            assert r['code']==t['code']
        if r['witness']==4:
            assert r['rare'] not in (None,3,7) and r['won_total']==0
        if r['flags'][3]:
            assert r['code'] in (1,2,3)
        for key in ('opened','closed'):
            assert (r[key]['force']>50.)==r[key]['flags'][1]
    np.testing.assert_array_equal(B,A[1:])
    s=group(rows)
    assert s['n']==sum(q['fail'] for q in rx)==396 and s['hit']==sum(q['same_failure'] for q in rx)
    assert s['geom']==10 and s['ready']==2 and s['slots']==314
    assert s['two']==sum(q['both_fail'] for q in rx)
    k=['same','both','open_only','close_only','both_first','both_success','both_fail','both_policy_first']
    terms={q:sum(r[q] for r in rx) for q in k}
    assert terms['both']==terms['both_success']+terms['both_fail']
    z=[group([r for r in rows if l<=r['length']<=u and r['code']==1]) for l,u in ((1,1),(2,8),(9,32),(33,375))]
    assert z[0]['n']==35 and z[0]['two']==terms['both_first']
    return dict(original=digest(HERE/'caseOriginal119.json'),replay=digest(HERE/'caseReview119.json'),
        ledger=digest(file),grip_mm=d['grip_error_mm'],matrix=A,total=s,mechanical=terms,
        outcomes=[group([q for q in rows if q['code']==j]) for j in range(1,5)],contact=z,
        tasks=[group([q for q in rows if q['task']==j]) for j in range(5)],
        witnesses=[group([q for q in rows if q['witness']==j]) for j in range(5)],
        matched=evidence(rows),detail=[dict(number=q['number'],anon=q['anon'],bank=q['bank'],code=q['code'],
            task=q['task'],tag=q['tag'],rare=q['rare'],witness=q['witness'],length=q['length'],exact=q['exact'],
            ready=q['ready'],geo=q['flags'][3],replay=q['tape']['code'],step=q['tape']['length'],
            neutral=[q['opened']['flags'][1],q['closed']['flags'][1]]) for q in rows])


if __name__=='__main__':
    print(json.dumps(value(audit(Path(sys.argv[1]))),allow_nan=False,sort_keys=True))
