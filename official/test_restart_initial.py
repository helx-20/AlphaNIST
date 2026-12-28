"""Inject a wrong first draw and allow later simulated trajectories to diverge."""
from pathlib import Path
from restart_initial import TASKS,trials,checked


def run(root):
    for arm in TASKS:
        ref=trials(root,arm,36)
        for s,(b,a,x) in ref.items():
            for i in range(4):
                seen=[]
                emit=checked(lambda *v:seen.append(v),ref)
                f=[b,a,x or 'new parent']
                if i:
                    f[i-1]='wrong'
                emit('GROW_ACTION',s,0,*f)
                for j in range(1,32):
                    emit('GROW_ACTION',s,j,'later','later','later')
                try:
                    emit('GROW_BEFORE_UPDATE',s,'stop')
                except RuntimeError:
                    assert i in (1,2) or (i==3 and x is not None)
                    assert seen[-1][0]=='RESTART_INITIAL_MISMATCH'
                else:
                    assert i==0 or (i==3 and x is None)
                    assert seen[-1]==('RESTART_INITIAL_OK',s,32)
    print('INITIAL_CHECK_OK 6x2x4')


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
