from action_build import *
from tempfile import TemporaryDirectory


def run():
    with TemporaryDirectory() as d:
        original=None
        for tag,(shared,bonus) in ARMS.items():
            folder=Path(d)/f'renew76{tag}v1'
            proof=seal(REPO,folder,True)
            assert proof['shared']==shared and proof['bonus']==bonus and proof['beta']==4.
            assert proof==seal(REPO,folder,False)
            if original:
                assert {k for k in original if original[k]!=proof['sha'][k]}=={'renew_plan.py','commit_guard.py'}
            original=proof['sha']
        (folder/'action_signal.py').write_bytes(b'wrong')
        try:
            seal(REPO,folder,False)
        except AssertionError:
            print('crossed builds consistent, modified signal rejected')
        else:
            raise AssertionError('wrong build accepted')


if __name__=='__main__':
    run()
