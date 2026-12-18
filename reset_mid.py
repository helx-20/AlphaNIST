"""Matched per-slot normal draws. Identical rules and simulator horizon as split_sim."""
from split_sim import run,ROOT,TASKS
import sys

REPEATS=4


def config(rep):
    return f"reset_mid_{rep}",74000000+1000*rep


if __name__=="__main__":
    idx=int(sys.argv[1])
    assert 0<=idx<40*REPEATS
    folder,seed=config(idx//40)
    (ROOT/folder).mkdir(exist_ok=True)
    run(TASKS[idx%20],bool((idx//20)%2),ROOT/folder,seed,large=True,reset_risk=True)
