"""Restart checks against actual PRNG fingerprints, with local log-digest fixtures."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os,sys
from price_source import resolve,digest


def reject(fn,x):
    try:
        fn(x)
    except AssertionError:
        return
    raise AssertionError('accepted broken restart')


def run():
    folder,pin,_,_=resolve(76,'price')
    sys.path[:0]=[str(folder),str(pin)]
    from renew_check import align
    def read(stem):
        return json.loads(Path(stem+'.json').read_bytes())
    opening=Path.cwd()
    references={n:read(f'SearchGrowplainS76U{n}') for n in (36,4000)}
    record=read('RenewPriceS76U36')
    with TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            # Full training logs stay on the training node. This exercises the rules
            # on the saved actions, without claiming to reverify those logs here.
            for n,d in references.items():
                f=Path(f'SearchGrowplainS76U{n}.log')
                f.write_text('log digest fixture '+str(n))
                d['log']=digest(f)
                f.with_suffix('.json').write_text(json.dumps(d))
            Path('RenewPriceS76U36.json').write_text(json.dumps(record))
            result=align(record)
            assert [x['reference_steps'] for x in result['equal_counts']]==[36,4000]
            for field,index in [('before',1),('after',8),('before',0)]:
                y=deepcopy(record)
                y['actions'][0][field][index]='0'*64
                reject(align,y)
            y=deepcopy(record)
            y['actions'][1]['update']='0'*64
            reject(align,y)
            for k in ('ticks','entropy_on','age','updates'):
                y[k]=references[4000][k]
            y['actions']=deepcopy(record['actions'])
            full=align(y)
            assert all(v['matches_own_pilot'] for v in full['equal_counts'])
            y['actions'][0]['actions'][0]='0'*64
            reject(align,y)
            y['actions'][0]=references[4000]['actions'][0]
            assert not align(y)['equal_counts'][0]['matches_own_pilot']
            y['first'][1][0]='0'*64
            reject(align,y)
        finally:
            os.chdir(opening)
    print('Both archived streams, complete chains, same-stream actions, reset uniforms and mismatch cases passed')


if __name__=='__main__':
    run()
