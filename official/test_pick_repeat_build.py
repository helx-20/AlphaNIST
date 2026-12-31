"""Verify new streams, transfer keys and the entire 84k common parent lineage."""
import ast
import numpy as np
from pick_repeat_build import derive,original,ORACLE


def extracts(raw,targets):
    v=ast.parse(raw)
    ns={'np':np,'N':4096}
    for f in v.body:
        if isinstance(f,ast.FunctionDef) and f.name in targets:
            exec(compile(ast.Module([f],[]),'read_only','exec'),ns)
    assert all(k in ns for k in targets)
    return ns


def test():
    for tag in ('mixed','wpick'):
        t,p=derive(tag,'f'*40)
        prefix='packet' if tag=='mixed' else 'wpick'
        assert b'90,91' in t['more_plan.py'] and b'self.first==90' in t['search_trial.py']
        assert b'S90U' in p[prefix+'_state.py'] and b'rank=seed-90' in p[prefix+'_replay.py']
        assert b"'pick86'" in p[prefix+'_transfer.py']
        assert ORACLE.encode() in p['pick_bracket.py']
        assert b"'shuffle'" in t['packet_rollout.py']
        assert original(tag)['reach.json']==t['reach.json']
        for body in [*p.values(),t['search_trial.py'],t['packet_rollout.py']]:
            ast.parse(body)
        targets=('number','local')
        funcs=extracts(t['packet_rollout.py'],targets)
        if tag=='wpick':
            sel=extracts(t['wpick_rollout.py'],('selector',))['selector']
        else:
            sel=extracts(t['packet_rollout.py'],('shuffle_order',))['shuffle_order']
        for i in range(1,2001):
            nxt=i+6000
            assert funcs['number'](i)==np.random.default_rng([977512,nxt]).integers(4)
            for r in (0,1):
                seed=funcs['local'](i,r)
                assert seed==10000000+100*nxt+19*r
                if tag=='wpick':
                    got,u=sel(i,r,4096)
                    ref=np.random.default_rng([118840,nxt,r])
                    assert np.array_equal(got,ref.permutation(16384)) and u==ref.random()
                else:
                    assert np.array_equal(sel(seed,4096).ravel(),np.random.default_rng(seed+10).permutation(16384))
    print('both builds match 8000 complete permutations of length 16384')


if __name__=='__main__':test()
