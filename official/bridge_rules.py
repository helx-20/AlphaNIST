"""Validation-only grid and frozen 0.4x policy pairs. All runs under a common volume."""
import hashlib
import json
from pathlib import Path
import re

BANKS={
    8741:'3dab54f39b8247f86ef75a69f02b16b72c0799987c1f479ed7df41c41ce88f69',
    2454000:'cc148ee4533470a6114c46e09040e29b968a7300d2f22dfd765f7ae2b0c5ee5f',
    2454100:'1727fade06416cbb068da51629c87abd0cedefb3c05275aa7e72841d76b825b9',
    2454200:'6d6d4082dda5962d7cf180b815f92cca9cf32956276da1fad909e5c819ab61cb',
    2454300:'8159e9c56b21436577b0b80b2002eb571915ad2270216055837cf26a30f6762d',
}
VALID={
    2458000:'e8118278a61e49fcf8fa75fb9b4246d5c19ee608f17ea8362e3695581c5fd78b',
    2458100:'211352730705dc8289dc208af95ad8d578b0b49e6d1d3ec6a2123e460d956066',
    2458200:'a886f71b84e2bc67eaf7129446e3718644dea0013930a03d5b3961cb6c662d05',
    2458300:'0b60ece9d641c6e9be5611c5cebbb1cd58b74e263e79e258202749430765ad79',
}
DEV=tuple(VALID)[:2]
CONFIRM=tuple(VALID)[2:]
TEST=tuple(BANKS)
RATES=(.005,.02,.10,.35,.70,.95)


def table(root,seed):
    if seed in VALID:
        p=root/'search45'/'wave8'/str(seed)/'bank.pt'
        sha=VALID[seed]
    else:
        p=root/'fiveBanks'/str(seed)/'bank.pt'
        sha=BANKS[seed]
    assert digest(p)==sha
    return p

EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
RISK='892f85b319d0e02f5b24e84b323f5da43a9123ca18567fdf0be1302635b88e49'
RFILE='training/target20/search/StepwiseGrowplainS92U4000/risk-128000.pt'
ORIGINAL='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
OFILE='work/jobs/BendwGrowplainS94U4000/logs/rsl_rl/nist/2027-01-01_07-48-04_five_4096_0/model_113000.pt'
PAIRS={"fsta":["work/host79/exp128/work/jobs/CleanRowsfstaGrowplainS96U12000/logs/rsl_rl/nist/",125],"fdea":["work/host79/exp128/work/jobs/CleanRowsfdeaGrowplainS96U10000/logs/rsl_rl/nist/",123],"fdta":["work/jobs/CleanRowsfdtaGrowplainS96U6000/logs/rsl_rl/nist/",119]}
STAGE='training/bridge141'
VERSION='bridge141a'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,d):
    data=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with p.open('xb') as f:
        f.write(data)
    return digest(p)


def source(root,name):
    assert root.is_absolute()
    if name=='base':
        return dict(name=name,path=OFILE,sha=ORIGINAL)
    name_ok=re.fullmatch('([a-z]{4})([0-9]{3})',name)
    assert name_ok
    arm,n=name_ok.groups()
    pref,last=PAIRS[arm]
    assert 113<int(n)<=last
    record=json.loads((root/STAGE/(name+'.json')).read_bytes())
    assert record['name']==name and re.fullmatch('[a-f0-9]{64}',record['sha'])
    assert re.fullmatch(pref+r'[0-9_-]+_five_4096_0/model_'+n+'000.pt',record['path'])
    assert not (root/record['path']).is_symlink()
    return record


def location(root,name,code,seed,card):
    assert re.fullmatch('[jh][0-7]',card) and seed in (*VALID,*TEST)
    assert name=='base' or re.fullmatch('[a-z]{4}[0-9]{3}',name)
    assert (code=='old')==(name=='base')
    assert code=='old' or code=='new' or (code=='high' and seed not in DEV) or (
        seed in DEV and re.fullmatch('p[0-5]',code))
    return root/STAGE/name/code/(str(seed)+card)


def authorize(root,name,code,seed,card):
    out=location(root,name,code,seed,card)
    mark=source(root,name)
    spec=dict(name=name,code=code,seed=seed,card=card,old=ORIGINAL,new=mark['sha'],
              source=EVAL,bank={**VALID,**BANKS}[seed],risk=RISK,version=VERSION,factor=0.4)
    if code=='old':
        return out,1.,spec
    grid=root/STAGE/'grid.json'
    g=json.loads(grid.read_bytes())
    assert g['old']==ORIGINAL and g['risk']==RISK and g['dev']==list(DEV) and len(g['levels'])==len(RATES)
    spec['grid']=digest(grid)
    if seed in DEV:
        return out,-1. if code=='new' else g['levels'][int(code[1])],spec
    lock=root/STAGE/('lock-'+name+'.json')
    l=json.loads(lock.read_bytes())
    assert l['model']==mark and l['grid']==spec['grid'] and l['dev']==list(DEV)
    assert 0<=l['level']<1 and l['level']==g['levels'][l['winner']]
    spec['lock']=digest(lock)
    return out,-1. if code=='new' else l['level'],spec
