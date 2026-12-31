"""Reject mismatches, bind physical lineage, guard seed and unit coupling."""
from short_build import derive,original,repeat,LENGTHS,BASE80,ORACLE
import ast


def test():
    rev='f'*40
    for k,t in LENGTHS.items():
        for seed in ((90,) if k.endswith('b') else (80,)):
            train,proof=derive(k,seed,rev)
            old=original('wpick') if seed==80 else repeat('wpick',rev)[0]
            assert {k for k in old if old[k]!=train[k]}=={'commit_guard.py','search_trial.py'}
            for tag,src in [('short_rollout.py',train),('short_audit.py',proof)]:
                assert f'UNIT = {t}\n'.encode() in src[tag]
            assert (b'[118840,step+6000,rank]' in train['wpick_rollout.py'])==(seed==90)
            assert (b'[118840,u+6000,rank]' in proof['short_audit.py'])==(seed==90)
            assert (BASE80 if seed==80 else ORACLE).encode() in proof['pick_bracket.py']
            assert f'S{seed}U'.encode() in proof['wpick_state.py']
            assert f'rank=seed-{seed}'.encode() in proof['wpick_replay.py']
            assert f'family=\'{k.capitalize()}\''.encode() in train['search_trial.py']
            assert f'unit={t},start='.encode() in proof['wpick_review.py']
            assert rev.encode() in proof['wpick_state.py']
            for key,b in proof.items():
                if key.endswith('.py'):
                    ast.parse(b)
    for k,s in [('wpick',80),('single',82),('eighth',84),('mixed',90),('eighthb',80),('single',90)]:
        try:
            derive(k,s,rev)
        except AssertionError:
            pass
        else:
            raise AssertionError((k,s))
    from short_build import winner
    from piece_stats import compare,ARMS
    from matched_signal import inspect
    import piece_stats
    import numpy as np
    rng=np.random.default_rng(736)
    x=rng.normal(size=(96,3,4,23))*np.array([1,1,.4,.3])[None,None,:,None]+1.5
    s=rng.random((len(x),2,4))
    rows=[dict(self=v@v.transpose(0,2,1),other=v@(x.sum(0)-v).transpose(0,2,1),
               shuffle=t[0],order=t[1]) for v,t in zip(x,s,strict=True)]
    z=compare(rows)
    a=inspect(rows,piece_stats)
    a['gram']=z['source']='test'
    assert winner(z,a)=='S'
    z['items']['E_W_update_error']['hi']=z['items']['S_W_update_error']['hi']
    assert winner(z,a)=='E'
    a['detail']['ER_update']['gain']=False
    assert winner(z,a)=='S'
    a['detail']['SW_update']['gain']=False
    assert winner(z,a) is None
    print('4 families, 6 invalid builds and 4 screen checks passed')


if __name__=='__main__':
    test()
