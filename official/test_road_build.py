"""Validate all twelve continuation builds, two clocks, and the pre-update gate."""
import json,os,sys,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from road_build import advance,original,write,HERE
from road_parent import law,connect,validate,ARMS,phase,ENTRY
from road_initial import trials,observe


def reject(f,*a):
    try:
        f(*a)
    except (AssertionError,KeyError,RuntimeError):
        return
    raise AssertionError('bad input accepted')


def entry(tag,k,upstream):
    p=json.loads(upstream)
    if k==100 and (HERE/('road117'+tag+'100.json')).exists():
        return json.loads((HERE/('road117'+tag+'100.json')).read_bytes())
    a=phase(k)
    s=a['first']-2
    sample=p.copy()
    sample.update(age=k*1000,steps=a['steps'],count=a['count'],code=ENTRY[tag] if k==100 else '1'*40,
                  upstream=sha256(upstream).hexdigest(),actor=sha256(str(k).encode()).hexdigest(),
                  previous=p['actor'],job=f'{ARMS[tag]}GrowplainS{s}U4000',seeds=[s,s+1])
    return sample


def fake_guard(temp,k):
    s=phase(k)['first']
    for tag in ARMS:
        name='Search' if tag=='plain' else ARMS[tag]
        p=temp/f'{name}GrowplainS{s}U36.json'
        p.write_text(json.dumps(dict(stem=p.stem,age=k*1000+36,entropy_off=0,entropy_on=36,solver_faults=0,
                          actions=[dict(seed=i,before=['b'],after=['a'],actions=[tag]) for i in (s,s+1)])))
    for tag in ARMS:
        for n in (36,4000):
            ref=trials(temp,tag,k,n)
            for i in (s,s+1):
                def fire(b='b',x=tag,count=32):
                    out=[]
                    capture=observe(lambda *args:out.append(args),ref)
                    for t in range(count):
                        capture('GROW_ACTION',i,t,b,'a',x)
                    capture('GROW_BEFORE_UPDATE',i,'u')
                    assert out[-1]==('RESTART_INITIAL_OK',i,32)
                fire()
                reject(fire,'b',tag,31)
                if n==4000:
                    reject(fire,'b','bad')
                if ref is not None:
                    reject(fire,'bad')


def generate():
    for tag in ARMS:
        before=original(tag)[0]
        up=before['reach.json']
        for k in (100,104,108,112):
            row=entry(tag,k,up)
            validate(row)
            connect(row,up)
            reject(connect,row,up+b' ')
            for key,val in row.items():
                reject(validate,dict(row,**{key:('bad' if isinstance(val,str) else [] if isinstance(val,list) else -1)}))
            for other in ARMS:
                if tag!=other:
                    reject(validate,dict(row,law=law(other)))
            raw=json.dumps(row,indent=2).encode()
            code,proof=advance(tag,k,'3'*40,raw,up)
            assert code['reach.json']==raw
            for f in ('train.py','flow_hook.py','flow_paths.py','search_training.py','target_training.py'):
                assert code[f]==before[f]
            if tag=='backdeep':
                assert code['return_index.py']==before['return_index.py']
            if tag=='stepwise':
                assert code['clock_index.py']==before['clock_index.py'] and code['clock_state.py']==before['clock_state.py']
            with TemporaryDirectory() as td:
                root=Path(td)
                d=root/'train'
                a=root/'proof'
                write(d,code,True)
                write(a,proof,True)
                env=dict(os.environ,PYTHONPATH=str(a)+os.pathsep+str(d))
                test=f"""
import more_audit as r,more_state as st,more_plan as pl,more_transfer as mt
import test_more_state as t
from pathlib import Path
import grow_source
assert pl.SEEDS==st.SEEDS==({phase(k)['first']},{phase(k)['first']+1})
assert pl.AGES==tuple(range({k*1000+1000},{k*1000+4001},1000))
for n in (36,4000):
 tr=r.Trial('growplain',{phase(k)['first']},n)
 assert tr.stem==st.ident('growplain',{k*1000}+n)[0]
 assert tr.stem=='{ARMS[tag]}GrowplainS{phase(k)['first']}U'+str(n)
 assert tr.entropy==.006 and tr.arm=='control'
for age in pl.AGES:
 assert mt.location(Path('/tmp'),'growplain',age).parents[1].name=='road{k+4}{tag}'
t.test()
"""
                subprocess.run([sys.executable,'-c',test],env=env,cwd=root,check=True)
            print(tag,k,'checked through',k+4)
            up=raw


if __name__=='__main__':
    for k in (100,104,108,112):
        with TemporaryDirectory() as name:
            fake_guard(Path(name),k)
    generate()
