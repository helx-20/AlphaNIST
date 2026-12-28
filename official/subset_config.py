"""Selection and inference settings fixed after the six development pools."""
METHODS=('time','balance','subset')
CODES='CBX'
TUNING=dict(loops=4,alpha=.55,beta=4.,reg=.05,width=12)
RANK=64
PILOT=range(980990,980992)
FORMAL=range(981000,981096)
STATS_SEED=981096
REPS=10000


def schedule(name):
    assert name in ('pilot','formal')
    return PILOT if name=='pilot' else FORMAL


def serial(index,group):
    """Four independent pairs of permutation seeds per pool. Shared only across methods."""
    assert 0<=group<4
    if index in PILOT:
        return 72992+4*(index-PILOT.start)+group
    assert index in FORMAL
    return 73000+4*(index-FORMAL.start)+group
