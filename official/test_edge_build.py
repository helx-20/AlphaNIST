"""End-to-end CPU checks on the two generated schedules and a CPU mock of the restoration bridge."""
from types import ModuleType
from unittest.mock import patch
import sys,tempfile,torch
from edge_build import ARMS,vary,HERE,digest,json


def module(name,body):
    m=ModuleType(name)
    exec(compile(body,name,'exec'),vars(m))
    return m


def fixture(name,ref):
    raw=(HERE/name).read_bytes()
    assert digest(raw)==ref
    return raw.decode()


def replay(levels):
    ix=fixture('test_clock_index.py','7a69c2e2b12c40cad8ab0ee9a258f4f3baa8109b0d3e8bd312abe8befe0db846')
    q=module('edge_votes',ix.replace('x.moves[1,1,0]','x.moves[2,1,0]'))
    for flag in (False,True):q.test_votes(flag)
    q.test_draw()
    raw=fixture('test_clock_check.py','475d63a685303a78cf090047f97a782e75d9464c00d28b6ec7b0ac1985551022')
    raw=raw.replace('(3 if adapt else 1)',f'({len(levels)} if adapt else 1)')
    raw=raw.replace('n=560','n=1800')
    obj=module('edge_replay',raw)
    obj.run(True)
    obj.run(False)


def bridge(levels):
    raw=fixture('test_clock_state.py','33e421764e43d7e1ec94c5012e5f705edcb213b7e6c9b2803c438fc06a448e7a')
    for n in (9,16,17,350):
        seen={0,*[k for k in levels if k<n]}
        src=raw.replace('n=64','n=13').replace('range(32)',f'range({n+32})')
        src=src.replace('t in (10,11,16,17,18,23,27,28,30,31)',f't>={n-1}')
        src=src.replace('done&(t==10)',f'done&((t=={n-1})|((t<{n+10})&(r.bank.offset>0)))')
        src=src.replace('unsafe|(done&(t in (16,17,18,23)))','unsafe')
        src=src.replace('clock=11-',f'clock={n}-').replace('if t==10:',f'if t=={n-1}:')
        src=src.replace('r.end(32)',f'r.end({n+32})').replace('{0,2,4,8}',repr(seen))
        src=src.replace('assert (r.age()[ids]==0).all()',
                        'assert (r.age()[ids]==0).all()\n                assert (350-raw.episode_length_buf[j]==350-clock).all()')
        module('edge_state',src).test(True)


def random_gate(src,tag):
    rule=module('edge_initial',src['edge_initial.py'])
    import pathlib
    with tempfile.TemporaryDirectory() as root:
        root=pathlib.Path(root)
        (root/'edge_draws.json').write_bytes(src['edge_draws.json'])
        ref=rule.trials(root,tag,112,36)
        assert ref==rule.trials(root,tag,112,4000)
    for seed,target in ref.items():
        for shift in (-1,0,1,2,31,32,63,64):
            logs=[]
            emit=rule.observe(lambda *x:logs.append(x),ref)
            for j in range(32):
                b,a=target['before'][j],target['after'][j]
                emit('GROW_ACTION',seed,j,b+'x'*(j==shift),a+'y'*(j+32==shift),
                     target['first'] if j==0 and shift!=64 else 'unused')
            try:emit('GROW_BEFORE_UPDATE',seed,32)
            except RuntimeError:
                assert shift>=0 and logs[-1][0]=='RESTART_INITIAL_MISMATCH'
            else:
                assert shift<0 and logs[-1]==('RESTART_INITIAL_OK',seed,32)


def run():
    torch.set_num_threads(2)
    original=torch.random.get_rng_state()
    for tag,levels in ARMS.items():
        src,proof=vary(tag,'1'*40,(HERE/'StepwiseGrowplainS94U4000.json').read_bytes(),
                       (HERE/'edge_initial.py').read_bytes())
        random_gate(src,tag)
        with patch.dict(sys.modules):
            sys.modules['pool_catalog']=module('pool_catalog','WIDTH=4096\nSIZE=262144')
            sys.modules['clock_index']=module('clock_index',src['clock_index.py'])
            sys.modules['clock_state']=module('clock_state',src['clock_state.py'])
            sys.modules['clock_check']=module('clock_check',proof['clock_check.py'])
            replay(levels)
            bridge(levels)
        print('EDGE_OK',tag,levels)
    assert torch.equal(original,torch.random.get_rng_state())


if __name__=='__main__':
    run()
