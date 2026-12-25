"""Replay result verification using synthetic 288-batch metadata, including an identical list."""
import copy
from test_stop_stats import example
from stop_stats import evaluate
from stop_verify import results
from stop_note import note


def run():
    for short in (False,True):
        a,z=example(short)
        r=evaluate(a,z)
        r.update(mode='formal',fit=[20100,20195],test=[20196,20387],tally={k:dict(n=len(b['x'])) for k,b in z.items()})
        out=note(results(r,a))
        assert '保留' in out and '终局' in out and '192' in out
        assert ('逐对相同' in out)==short
        if short:
            continue
        for i in range(7):
            x=copy.deepcopy(r)
            q=x['detail']['32']
            if i==0:
                q['flow'][1][2]+=1
            elif i==1:
                q['hindsight']['raw']['cost']*=.75
            elif i==2:
                q['model']['price']*=1.01
            elif i==3:
                q['fixed']=q['fixed']%3+1
            elif i==4:
                x['stats']['rows']['16']['none']['raw']['joint'][0]+=.01
            elif i==5:
                x['stats']['rows']['32']['fixed']['adam']['value']+=.001
            else:
                x['totals'][0][4]+=1
            try:
                results(x,a)
            except AssertionError:
                continue
            raise AssertionError(i)
    print('12-contrast recomputation, rollout counts, fixed choice, hindsight bound and corruptions OK')


if __name__=='__main__':
    run()
