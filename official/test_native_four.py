"""Check four-rank mismatch rejection on CPU without loading or writing any training data."""
import sys
from pathlib import Path
from unittest.mock import patch as override
from types import SimpleNamespace as NS
import torch.distributed as dist
from native_four import patch, SOURCES

def check(original,root):
    program=patch((original/'continuation.py').read_text())
    import types
    ev=types.ModuleType('run_event')
    ev.event=lambda *p,**kw:None
    for key in SOURCES:
        code=(root/('clean130'+key+'a')/'core/continuation.py').read_text()
        assert code==program
    functions={}
    with override.dict(sys.modules,dict(run_event=ev)):
        exec(compile(program,'continuation.py','exec'),functions)
    def sync(width,bad):
        def fill(buffer,entry):
            assert len(buffer)==width==4
            for i in range(width):
                buffer[i]=entry+('other' if i==bad else '')
        runner=NS(env=NS(num_envs=4096,device='cpu'),is_distributed=True,current_learning_iteration=0)
        path=Path('2027-01-01_07-48-04_five_4096_0/model_113000.pt')
        def load(p,strict,map_location):
            assert p==str(path) and strict is True and map_location=='cpu'
            runner.alg=NS(optimizer=NS(state={1:1},param_groups=[dict(lr=1e-4)]),learning_rate=1e-4)
            runner.current_learning_iteration=113000
        runner.load=load
        with override.object(Path,'resolve',return_value=path), override.object(dist,'is_initialized',return_value=True), override.object(dist,'get_world_size',return_value=width), override.object(dist,'all_gather_object',side_effect=fill):
            functions['restore'](runner,path,0)
            assert runner.current_learning_iteration==113001
    sync(4,None)
    for width,bad in [(2,None),(3,None),(5,None)]+[(4,i) for i in range(4)]:
        try:
            sync(width,bad)
        except ValueError as e:
            assert ('four synchronized ranks' if width!=4 else 'Different checkpoint paths') in str(e)
        else:
            raise AssertionError((width,bad))
    print('PASSED both packages, four-path agreement, three wrong worlds and four rank disagreements')


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
