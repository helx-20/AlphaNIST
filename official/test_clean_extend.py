"""Test only on temporary receipts. Do not create a training directory."""
from copy import deepcopy
import os
from pathlib import Path
import re
import sys
import subprocess
from tempfile import TemporaryDirectory
from clean_extend import PROGRAM,ORIGIN,BANK,SCREEN,SCORE,STAGE,layout,parent


def reject(call,*args):
    try:
        call(*args)
    except (AssertionError,KeyError,TypeError,ValueError):
        return 1
    raise AssertionError('accepted mismatched input')


def check(w):
    checks=0
    for index,(label,(v,m)) in enumerate(PROGRAM.items()):
        lr=1.5**index*1.e-5
        tag=f'Clean{m.capitalize()}{v}GrowplainS80U2000'
        h=str(index)*64
        ck=dict(iteration=86000,adam=1720020,lr=lr,sha=h,tail=index)
        risk=SCORE if m=='both' else '-'
        r=dict(checkpoint=ck,run=tag,code=STAGE[v],method=m,steps=524288000,updates=2000,
               bank=BANK,screen=SCREEN,parent=ORIGIN,score=risk,sha_log=h,sha_out=h,sha_launch=h,
               streams={s:dict(last_lr=lr,lr_sha=h) for s in ('80','81')},
               seeds={s:dict(counts=[262144000],mask_hits=0) for s in ('80','81')})
        if v in ('g','h'):
            r['twenty']={}
        assert parent(label,r)==(h,lr)
        for k in PROGRAM:
            if k!=label:
                checks+=reject(parent,k,r)
        for k in ['run','method','code','steps','parent','screen','score','sha_launch','updates','bank']:
            checks+=reject(parent,label,{**r,k:None})
        for k,y in [('adam',1680020),('iteration',86001),('tail',351),('lr',0.),('sha',ORIGIN)]:
            checks+=reject(parent,label,{**r,'checkpoint':{**ck,k:y}})
        for rank in ('80','81'):
            b=deepcopy(r)
            b['streams'][rank]['last_lr']=lr*1.5
            checks+=reject(parent,label,b)
            b=deepcopy(r)
            b['seeds'][rank]['mask_hits']=1
            checks+=reject(parent,label,b)
        files=layout(w,label,r)
        rows=512 if v in ('h','i') else 384
        assert f"'4096','{rows}','262144'" in files['audit/clean_review.py']
        assert f'ROWS={rows}\n' in files['core/clean_engine.py']
        s=files['core/pool_schedule.py']
        assert '==86001' in s and '==86000' in s and '==17039491072' in s and '==[1720020]*45' in s
        assert 'self.first==82 and self.updates==500' in files['core/search_trial.py']
        assert re.search(r'BASE=.(.{64})',files['audit/clean_review.py'])[1]==h
        if v in ('g','h'):
            rx=re.search("match=re.fullmatch\\(r'([^']+)'",files['audit/clean_phase.py'])[1]
            x=re.fullmatch(rx,f"Clean{m.capitalize()}{label}GrowplainS82U500")
            assert x and x[2]=='500' and not re.fullmatch(rx,tag)
        if '--exercise' in sys.argv[2:]:
            exercise(files,label,m,risk)
        link=files['core/clean_ancestor.py']
        os.environ.update(CLEAN_METHOD=m,CLEAN_VERSION=label,CLEAN_SCORE_SHA=risk)
        meta={}
        exec(link,meta)
        assert meta['PARENTS']=={'growplain':{'actor':h,'lr':lr}}
        for key in ('CLEAN_METHOD','CLEAN_VERSION','CLEAN_SCORE_SHA'):
            old=os.environ[key]
            os.environ[key]='mismatch'
            checks+=reject(exec,link,{})
            os.environ[key]=old
    print('OK',len(PROGRAM),checks)


def exercise(files,label,m,risk):
    """Use the sealed growplain imports. No training object, bank or GPU needed."""
    with TemporaryDirectory() as tmp:
        for f,t in files.items():
            name=Path(tmp)/f
            name.parent.mkdir(parents=True,exist_ok=True)
            name.write_text(t)
        env={**os.environ,'CLEAN_METHOD':m,'CLEAN_VERSION':label,'CLEAN_SCORE_SHA':risk,
             'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
        env['PYTHONPATH']=os.pathsep.join([tmp+'/core',tmp+'/audit',tmp,env.get('PYTHONPATH','')])
        code="""
import os
import search_trial,pool_schedule,pool_runtime,clean_review
from clean_ancestor import PARENTS
assert search_trial.PARENTS==pool_runtime.PARENTS==pool_schedule.PARENTS==PARENTS
assert clean_review.BASE==PARENTS['growplain']['actor']
t=search_trial.Trial('growplain',82,500)
assert t.arm=='control' and t.entropy==.006 and t.seeds==(82,83)
assert t.stem=='Clean'+os.environ['CLEAN_METHOD'].capitalize()+os.environ['CLEAN_VERSION']+'GrowplainS82U500'
assert all(pool_schedule.coefficient(500,i)==.006 for i in range(1,501))
for seed,u in [(80,500),(82,1000),(83,500)]:
    try:
        search_trial.Trial('growplain',seed,u)
    except AssertionError:
        continue
    raise AssertionError('invalid launch')
if os.environ['CLEAN_VERSION'] in ('lc','ld'):
    import clean_phase,twenty_review,clean_gram
    assert clean_gram.CUTS[:4]==(1,8,100,500)
print('LOADED',t.stem)
"""
        subprocess.run([sys.executable,'-B','-c',code],env=env,cwd=tmp,check=True)


if __name__=='__main__':
    check(Path(sys.argv[1]))
