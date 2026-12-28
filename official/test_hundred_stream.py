from pathlib import Path
from copy import deepcopy
import sys
from hundred_stream import collect,comparisons


def legacy():
    import json
    from hundred_stream import training_entry
    r=json.loads((Path(__file__).resolve().parent/'next103plain92.json').read_bytes())
    good=({},'s92plain92','P',92,r['audit'])
    assert training_entry(*good)=={'code':r['code']}
    for k,v in enumerate([{'code':r['code']},'s92tree92','M',96,'f'*64]):
        bad=list(good)
        bad[k]=v
        try:
            training_entry(*bad)
        except AssertionError:
            pass
        else:
            raise AssertionError(k)


def test():
    legacy()
    r={'seed':84,'before':list(range(32)),'after':list(range(1,33)),
       'actions':list(range(8,40)),'update':'T'}
    for key in ('before','after','actions'):
        for t in range(32):
            x=deepcopy(r)
            x[key][t]+=71
            v=comparisons(r,r,x,False)
            assert v['vs_pilot'][key]=={'first_change':t+1,'matches':31}
            assert v['first_action_matches_pilot']==(key!='actions' or t!=0)
            if t==0:
                try:
                    comparisons(r,r,x,True)
                except AssertionError:
                    pass
                else:
                    raise AssertionError('formal trial must match at first action')
            else:
                assert comparisons(r,r,x,True)['vs_pilot']==v['vs_pilot']
            if key!='actions':
                z=comparisons(r,x,r,False)
                assert z['vs_plain_'+key]==v['vs_pilot'][key]
            else:
                # Different training datasets need not generate the same action.
                assert comparisons(r,x,r,True)['vs_plain_before']['first_change'] is None
    print('32 positions x three signatures passed')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        rows=collect(Path(sys.argv[1]),88)['rows']
        for m in rows:
            print(m,[(x['vs_plain_before']['first_change'],x['vs_plain_after']['first_change'],
                      x['first_action_matches_pilot']) for x in rows[m]])
