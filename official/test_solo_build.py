"""Compare feedback bitwise under identical inputs and audit an empty allocation."""
import ast,sys,json,tempfile
from unittest.mock import patch
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import torch
from aim_live import feedback,ranking,constants,BASE
from solo_build import REPO,seal,PLAN,LIVE,ARMS
from solo_review import files
from solo_source import key,parse


def test():
    torch.set_num_threads(2)
    rng=torch.Generator().manual_seed(93123)
    n=4096
    mu,x,b=(torch.randn(n,8,generator=rng) for _ in range(3))
    b[:20]=0
    s=torch.rand(8,generator=rng)+.2
    z=torch.rand(n,8,generator=rng)+.2
    eps=torch.randn(n,8,generator=rng)
    with tempfile.TemporaryDirectory() as d:
        old=None
        for tag,reference in ARMS.items():
            dest=Path(d)/f'renew76{tag}v1'
            record=seal(REPO,dest,True)
            assert record==seal(REPO,dest,False) and record['tag']==tag
            assert record['ranking']==ranking(reference) and record['origin']==BASE and record['plan']==PLAN
            assert (record['ray'],record['target'])==constants(reference) and record['origin_live']==LIVE
            assert record['no_split'] and record['linear'] and not record['bonus']
            dest.with_suffix('.json').write_text(json.dumps(record))
            with patch('solo_review.revision',return_value='3'*40):
                info=files(dest)
            assert b'k=0' in info['renew_check.py'] and b'assert moves.shape==(0,11)' in info['aim_check.py']
            src=spec_from_file_location('localtest',dest/'aim_live.py')
            live=module_from_spec(src)
            src.loader.exec_module(live)
            for y in (mu,x):
                actual=live.feedback(tag,y,z,x,s,b)
                expect=feedback(reference,y,z,x,s,b)
                assert all(torch.equal(u,v) for u,v in zip(actual,expect,strict=True))
                score=(actual[0]*eps.double()).sum(1)
                assert torch.equal(score,(expect[0]*eps.double()).sum(1))
                if reference=='aimzero' and y is x:
                    assert not score.any()
            tree=ast.parse((dest/'renew_split.py').read_bytes())
            func,=[i for i in tree.body if isinstance(i,ast.FunctionDef) and i.name=='allocate']
            ns=dict(torch=torch,Plan=lambda *args:args)
            exec(compile(ast.Module(body=[func],type_ignores=[]),'allocate','exec'),ns)
            for free in (0,1,2,77,4096):
                age=torch.full((n,),8)
                age[:free]=0
                plan,stats=ns['allocate'](torch.arange(n)%5,age,torch.ones(n),torch.ones(n),rng,40,restricted=True)
                assert stats==(n-free,free,min(n-free,40),0)
                assert len(plan[0])==len(plan[3])==0
            if old is not None:
                assert {k for k,v in old.items() if record['sha'][k]!=v}=={'commit_guard.py','renew_plan.py'}
            old=record['sha']
            for a in range(73,77):
                assert parse(key(72,tag,a))==(72,tag,a)
            for bad in (f'i76{tag}73',f'u76{tag}77',f'u76{reference}73',f'u80{tag}78'):
                try:
                    parse(bad)
                except AssertionError:
                    pass
                else:
                    raise AssertionError(bad)
            print('OK',tag,'matching feedback, allocation, replay, source')


if __name__=='__main__':
    test()
