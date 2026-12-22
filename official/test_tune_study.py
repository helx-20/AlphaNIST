from tune_study import SLATE,CONFIG,GPUS,nominate,pick
from light_split import schedule


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid slate accepted')


def test():
    assert SLATE==('pulse','sparse','narrow','broad')
    assert set(GPUS.values())=={0,2,4,6} and set(GPUS)==set(SLATE)
    assert all(schedule(k)==CONFIG[k] for k in SLATE)
    assert [schedule(k) for k in SLATE]==[(4,100),(16,100),(8,200),(8,50)]
    c={k:20254 for k in ('ordinary',*SLATE)}
    assert nominate(c)[1] is None
    for k in reversed(SLATE):
        c[k]+=1
        assert nominate(c)[1]==k
    c['ordinary']+=2
    assert nominate(c)[1] is None
    reject(lambda:pick(c,SLATE[:-1]+('pulse',)))
    reject(lambda:nominate(dict(c,mean=20480)))
    reject(lambda:nominate(dict(c,pulse=20481)))
    reject(lambda:nominate(dict(c,narrow=True)))
    c['broad']+=24
    assert nominate(c)==(dict(pulse=-1,sparse=-1,narrow=-1,broad=23),'broad')
    print('TUNE_STUDY_OK')


if __name__=='__main__':
    test()
