"""Use both actual startup pilots to check the update chain and reject bad summaries."""
from copy import deepcopy
from pathlib import Path

from grow_refresh_note import ARMS,base,check_against_train,pair,validate


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('inconsistent update accepted')


def test():
    folder=Path(__file__).parent
    for name in ARMS:
        d,old=base(folder,name)
        previous=old['fit']['current']
        changes=d['changes']
        offsets=[[a['offsets'][j] for a in changes] for j in range(2)]
        src=d['refresh']
        check_against_train(d,src,offsets)
        wrong=deepcopy(offsets)
        wrong[1][2]+=1
        reject(lambda:check_against_train(d,src,wrong))
        for j,event in enumerate(src):
            tick=512*(j+1)
            paths=validate(event,previous,tick,True)
            assert paths['train']>paths['held']>0
            assert '%' in pair(event['fit'],'initial') and '%' not in pair(event['fit'],'uniform','failure_brier')
            reject(lambda:validate(event,previous,tick))
            reject(lambda:validate(event,'other',tick,True))
            for key in ('mass','bad','hit'):
                broken=deepcopy(event)
                broken['fit']['after']['initial']['tasks'][1][key]+=.1
                reject(lambda:validate(broken,previous,tick,True))
            previous=event['fit']['current']


if __name__=='__main__':
    test()
    print('GROW_REFRESH_NOTE_OK')
