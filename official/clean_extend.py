"""Versioned 86k -> 86.5k continuation preserving the respective clean recipes."""
from pathlib import Path
import hashlib
import json
import re
import sys

STAGE={'i':'da7ef4ee1ef52d591a85690dfc4b2684e284e36d19ce16cff12a0540384be5cd',
       'a':'503e1ebfd3f2cd65d581aa05384f671482bb9ed528a47bcd7b1fac685b72698a',
       'g':'29cc2e3c5c5bec538ee36e5a7b35475e427b91e3a79472fa220009191c266b8d',
       'h':'88a5fce04528e098cca78ad73794ee975545cb56963eee76acf6b5712453e45e'}
AUDITS={'twentyAudit153/clean_review.py':'fbaa3cd47b35f0ebf66579dcb8d75a16d82d0249ed798b934507225fd98b2079',
        'twentyAudit153/twenty_review.py':'f8b6fe05729a19e45c07ad0e01ca1fcdf59650e6e3b6c3fe1ba95c2a98b94d14',
        'phase157a/clean_phase.py':'c4474e7f813568fa19f2ae8aca744cb1ce4dff0c6f4b5315327af5e3b118b71c',
        'phase157a/phase_moment.py':'7642ffcb6da7b46c9df03cb277260f956c7f460d5f1918a01dc3fc35a6509a08'}
PROGRAM={'la':('i','base'),'lb':('a','rows'),'lc':('g','rows'),'ld':('h','both')}
ORIGIN='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
SCREEN='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
SCORE='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def match(x):
    return bool(re.fullmatch('[0-9a-f]{64}',x))


def parent(label,r):
    v,m=PROGRAM[label]
    tag=f'Clean{m.capitalize()}{v}GrowplainS80U2000'
    assert r['code']==STAGE[v] and r['run']==tag and r['method']==m
    assert r['parent']==ORIGIN and r['bank']==BANK and r['screen']==SCREEN
    assert r['score']==(SCORE if m=='both' else '-')
    assert r['updates']==2000 and r['steps']==524288000
    assert ('twenty' in r)==(v in ('g','h'))
    assert all(match(r['sha_'+k]) for k in ('log','out','launch'))
    ck=r['checkpoint']
    assert ck['iteration']==86000 and ck['adam']==1720020 and 0<=ck['tail']<=350
    assert match(ck['sha']) and ck['sha']!=ORIGIN
    lr=ck['lr']
    assert 9.99e-6<=lr<=.010001
    for i in ('80','81'):
        assert r['streams'][i]['last_lr']==lr
        assert not r['seeds'][i]['mask_hits']
        assert r['seeds'][i]['counts'][0]==262144000
    assert r['streams']['80']['lr_sha']==r['streams']['81']['lr_sha']
    return ck['sha'],lr


def layout(w,label,r):
    v,m=PROGRAM[label]
    actor,lr=parent(label,r)
    stage=w/('clean130'+v)
    raw=(stage/'version.sha').read_bytes()
    assert digest(raw)==STAGE[v]
    result={}
    for item in raw.decode().splitlines():
        h,f=item.split()
        assert not f.startswith('/') and '..' not in f and f not in result
        b=(stage/f).read_bytes()
        assert digest(b)==h
        result[f]=b.decode()
    for key,h in AUDITS.items():
        if v in ('a','i') and not key.endswith('clean_review.py'):
            continue
        b=(w/key).read_bytes()
        assert digest(b)==h
        result['audit/'+Path(key).name]=b.decode()

    def sub(f,a,b,n=1):
        assert result[f].count(a)==n,(f,a,result[f].count(a))
        result[f]=result[f].replace(a,b)

    # Only metadata and entry checks change. Guard against mixing up recipes.
    arg=f"'growplain':{{'actor':'{actor}','lr':{lr!r}}}"
    result['core/clean_ancestor.py']=("import os\n"
        f"assert os.environ['CLEAN_METHOD']=='{m}' and os.environ['CLEAN_VERSION']=='{label}'\n"
        f"assert os.environ['CLEAN_SCORE_SHA']=='{r['score']}'\n"
        "PARENTS={"+arg+"}\n")
    for name in ('pool_runtime.py','pool_schedule.py','search_trial.py'):
        sub('core/'+name,'from grow_source import PARENTS','from clean_ancestor import PARENTS')
    sub('core/search_trial.py','self.first==80 and self.updates in (8,36,200,500,1000,2000,4000)',
        'self.first==82 and self.updates==500')
    sub('core/search_trial.py','iteration==84001','iteration==86001')
    for x,y,n in [('84000','86000',1),('84001','86001',1),('1680020','1720020',2),('16515203072','17039491072',2)]:
        sub('core/pool_schedule.py',x,y,n)
    f='audit/clean_review.py'
    for x,y,n in [(ORIGIN,actor,1),('84000','86000',2),('84001','86001',1),
                  ('1680020','1720020',3),('16515203072','17039491072',2),
                  ('5.0625003495952114e-05',str(lr),1),('S80U','S82U',2),
                  ("'80'","'82'",4),("'81'","'83'",3),('(80,81)','(82,83)',1),
                  ('assert 0<u<=4000',f"assert u==500 and m=='{m}' and ver=='{label}'",1)]:
        sub(f,x,y,n)
    if v in ('h','i'):
        sub('audit/clean_review.py',"'4096','384','262144'","'4096','512','262144'")
        assert 'ROWS=512\n' in result['core/clean_engine.py']
    if v in ('g','h'):
        sub('core/clean_gram.py','(80,81)','(82,83)')
        sub('audit/twenty_review.py','(80,81)','(82,83)')
        sub('audit/clean_phase.py','(80,81)','(82,83)',2)
        sub('audit/clean_phase.py','(Rows|Both|Turn)gGrowplainS80U','('+m.capitalize()+')'+label+'GrowplainS82U')
        sub('test_clean_gram.py','910080','910082')
        sub('test_clean_gram.py','check(doc,80,1)','check(doc,82,1)',2)
    result['parent.json']=json.dumps(r,sort_keys=True,allow_nan=False)+'\n'
    for f,t in result.items():
        if f.endswith('.py'):
            compile(t,f,'exec')
    return result


def build(w,label,receipt,expected):
    encoded=receipt.read_bytes()
    assert digest(encoded)==expected
    r=json.loads(encoded)
    contents=layout(w,label,r)
    out=w/('clean130'+label)
    out.mkdir()
    for f,t in contents.items():
        k=out/f
        k.parent.mkdir(exist_ok=True)
        with k.open('xb') as fp:
            fp.write(t.encode())
    markers=''.join(digest(contents[k].encode())+'  '+k+'\n' for k in sorted(contents))
    with (out/'version.sha').open('xb') as f:
        f.write(markers.encode())
    print('EXTEND',label,digest(markers.encode()),r['checkpoint']['sha'])


if __name__=='__main__':
    build(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),sys.argv[4])
