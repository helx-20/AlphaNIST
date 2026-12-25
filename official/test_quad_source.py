"""Distinguish a verified log prefix from the update that wrote its checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,sys
from quad_source import exact_mark,digest,source


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('accepted an invalid prefix')


def simulated(path,n,extra,tail=0):
    seen=n+extra
    actual=0.001
    lines=[f'AUDIT 32 [] lr {actual}']
    for i in range(1,seen+1):
        actual=i/1e6
        lines.append(f'FOUR_ADAPT {i} {13369475072+i*524288} []')
        for rank in range(74,78):
            lines.append(f'POOL_UPDATE {rank} {i} 0.006 {actual}')
    sealed=(seen+1)*32 if n<4000 else n*32+tail
    if n==4000:
        lines.append(f'TRAIN_END {n*32} [0, 3, 5, 2, 0]')
    lines.append(f'VERIFIED model {n*32} {sealed}')
    path.write_text('\n'.join(lines)+'\n')
    def measure(i):
        return dict(observations=13369475072+i*524288,updates=i)
    def inspect(rows,k,first,rates):
        assert first==.001
        assert [int(s.split()[1]) for s in rows if s.startswith('FOUR_ADAPT ')]==list(range(1,k+1))
        assert rates==[[i/1e6 for i in range(1,k+1)]]*4
        return measure(k)
    d=dict(age=72000+n,ticks=n*32,lr=n/1e6,verified_at=sealed,quad=measure(seen),log=digest(path))
    with patch('quad_check.inspect',inspect):
        if extra>10 or (n==4000 and (extra or not 0<=tail<=350)):
            reject(lambda:exact_mark(path,d))
            return
        z=exact_mark(path,d)
        assert z['quad']==measure(n) and d['quad']==measure(seen)
        for k,v in [('log','x'),('ticks',n*32+1),('verified_at',sealed-1),('quad',measure(seen+1)),('lr',0)]:
            reject(lambda:exact_mark(path,dict(d,**{k:v})))


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        for n,k in [(1000,10),(2000,0),(3000,3),(4000,0),(3000,11),(4000,1)]:
            simulated(Path(folder)/'prefix.log',n,k)
        for tail in (-1,1,32,348,349,350,351,352):
            simulated(Path(folder)/'prefix.log',4000,0,tail)
    if len(sys.argv)>1:
        path,v=source(Path(sys.argv[1]),'n76quad73')
        p=json.loads((path.parent/'record.json').read_bytes())
        assert v['quad']['updates']==1000 and p['quad']['updates']==v['verified_prefix']['updates']==1010
        assert v['quad']['steps']==524288000 and p['quad']['steps']==529530880
        assert v['quad']['inner']==20000 and p['quad']['inner']==20200
        assert v['sha']==p['model']['sha']==digest(path)
        print('73k model, 1000 updates, 1010 verified prefix',v['sha'])
    if len(sys.argv)>2:
        path,v=source(Path(sys.argv[1]),'n76quad76')
        assert v['verified_prefix']==dict(tick=128348,updates=4000)
        assert v['quad']['steps']==2097152000 and v['quad']['inner']==80000
        assert v['sha']==digest(path)
        print('76k final model, drained 348 steps with zero extra updates',v['sha'])
    print('Four milestones, delayed verification, invalid boundaries and mismatched summaries OK')
