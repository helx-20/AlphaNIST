"""Exercise ordering, required files and negative controls on synthetic data only."""
from contextlib import chdir,redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from search_trial import START
from second_confirm import SKIPPED,FILES,REPEAT,TASKS,candidate,collect,derive,digest,freeze,locked,slate,triggers


def invalid(f):
    try:
        f()
    except (FileNotFoundError,AssertionError,ValueError,KeyError,FileExistsError):
        return
    raise AssertionError('invalid replication accepted')


def example(p,stamp,positive):
    models={}
    grouped={}
    training={}
    placement={}
    for i,k in enumerate(['start','c1','c2','m1','m2']):
        value=4000+(int(positive) if k[0]=='m' else 0)
        sha=START if k=='start' else str(i)*64
        models[k]=dict(by_task=[value]*5,success=5*value,sha=sha)
        grouped[k]=dict(by_task=[4*value]*5,success=20*value)
        if k!='start':
            training[k]=dict(model=dict(sha=sha))
            placement[k]=dict(gpu=2*(i-1),code='a'*40)
    blocks=[dict(seed=s,bank=str(s),models=models) for s in p['evaluation_seeds']]
    v=20 if positive else 0
    avg=dict(pp=200.*v/163840,interval=[.001 if positive else -.1,.1])
    result=dict(net_success=[v,v],models=grouped,contrasts=dict(pooled=dict(macro=avg)),
                passed=positive,trials_per_model=81920)
    return dict(tasks=list(TASKS),plan=p,lock=stamp,training=training,evaluations=blocks,
                result=result,host=dict(training=placement))


def put(path,data):
    path.write_text(json.dumps(data))
    return digest(path)


def choose(dev,base,w):
    assert dev['wave']==w
    if dev['nomination'] is None:
        return None
    return dict(wave=w,method=dev['nomination'],control='ordinary',updates=1000,entropy=0.,
                start=START,first_seeds=slate.seed_pair(w),evaluation_seeds=slate.tables(w))


def fixture(r,last,skip):
    # Admissions retain the first passing group 6 and its separate run 30.
    before=[]
    for w in (1,3,4,2,5,6,30,7):
        d=slate.folder_for(r,w)
        d.mkdir(exist_ok=False,parents=True)
        h=put(d/'choice.json',dict(wave=w,passed=w==6))
        before.append((w,h))
    data={}
    for w in range(8,last+1):
        src=dict(wave=w,nomination=None if w in skip else 'cellvar')
        if w in skip:
            put(Path(FILES[w][0]),src)
            continue
        d=slate.folder_for(r,w)
        d.mkdir(exist_ok=False)
        h=put(d/'screen.json',src)
        p=choose(src,None,w)
        p.update(prior=[dict(wave=i,lock=z) for i,z in before[1:]],
                 reference_tables=[],screen=h)
        stamp=put(d/'choice.json',p)
        before.append((w,stamp))
        data[w]=example(p,stamp,w==last)
        put(Path(FILES[w][1]),data[w])
    return before,data


def check(last,skip):
    r=Path.cwd()
    logs,data=fixture(r,last,skip)
    n=last-7
    hashes={w:digest(Path(FILES[w][0])) for w in skip}
    with patch.dict(SKIPPED,hashes,clear=True),patch.object(slate,'ADMITTED',tuple(logs)),patch.object(slate,'reference',return_value=None), \
         patch.object(slate,'choose',side_effect=choose),patch.object(slate,'initial_refs',return_value=[]), \
         patch.object(slate,'run',side_effect=lambda root,h,w:data[w]):
        p=derive(r,last,replay=True)
        assert p['counts']==dict(screened=n,tested=n-len(skip),passed=1,among_possible=10)
        assert p['first_seeds']==[190,192] and p['evaluation_seeds']==[2481000,2481100,2481200,2481300]
        assert p['repeat_of']==last and p['prior'][5]['wave']==30
        for w in range(8,last):
            file=Path(FILES[w][int(w not in skip)])
            content=file.read_bytes()
            file.unlink()
            invalid(lambda:derive(r,last))
            file.write_bytes(content)
            if w in skip:
                # This valid non-nominating report is byte-different and must be rejected.
                put(file,dict(wave=w,nomination=None,comment='modified'))
                invalid(lambda:derive(r,last,replay=True))
                file.write_bytes(content)
                with patch.dict(SKIPPED,{},clear=True):
                    invalid(lambda:derive(r,last))
        rows=p['completed']
        if len(rows)>1:
            invalid(lambda:triggers(rows[1:],p['prior']))
        invalid(lambda:triggers(rows,[x for x in p['prior'] if x['wave']!=30]))
        if p['counts']['tested']>1:
            earlier=deepcopy(rows)
            earlier[0].update(passed=True,net=[2,1],interval=[.01,.2])
            invalid(lambda:triggers(earlier,p['prior']))
        # A failed last pair cannot be selected.
        neg=deepcopy(rows)
        neg[-1].update(passed=False,net=[0,1])
        invalid(lambda:triggers(neg,p['prior']))
        with redirect_stdout(io.StringIO()):
            freeze(r,last)
        stamp=digest(slate.folder_for(r,REPEAT)/'choice.json')
        assert candidate(r,stamp,REPEAT)[1]==p
        invalid(lambda:locked(r,stamp,REPEAT))
        with patch.object(slate,'ADMITTED',tuple(logs)+((REPEAT,stamp),)):
            assert locked(r,stamp,REPEAT)[1]==p
            invalid(lambda:locked(r,'0'*64,REPEAT))
            invalid(lambda:freeze(r,last))
            if skip:
                file=Path(FILES[skip[0]][0])
                saved=file.read_bytes()
                file.write_bytes(saved+bytes([10]))
                assert json.loads(saved)==json.loads(file.read_bytes())
                invalid(lambda:locked(r,stamp,REPEAT))
                file.write_bytes(saved)
            altered=deepcopy(data[last])
            altered['result']['net_success'][0]+=1
            put(Path(FILES[last][1]),altered)
            invalid(lambda:locked(r,stamp,REPEAT))


if __name__=='__main__':
    for last,skip in [(8,()),(9,(8,)),(10,(9,)),(17,(9,12,15))]:
        with TemporaryDirectory() as t,chdir(t):
            check(last,skip)
    print('SECOND_CONFIRM_OK')
