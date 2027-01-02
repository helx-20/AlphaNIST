"""Paired native reconfirmation of all 114k and 120k models, historical device order."""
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
    assert seed in TEST
    root=root.parent.parent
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
PAIRS={'h':'work/jobs/','j':'work/host79/exp128/work/jobs/'}
STAGE='training/orig145'
VERSION='origin145a'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,d):
    data=(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with p.open('xb') as f:
        f.write(data)
    return digest(p)


CARDS=('o0','o0','o1','o0','o1')


def source(root,name):
    assert root.is_absolute()
    if name=='base':
        return dict(name=name,path=OFILE,sha=ORIGINAL,risk=RISK,rfile=RFILE)
    m=re.fullmatch(r'(fnhb|fcha|ffhb|fnhz|fcjz|ffjz|fnhd|fcjd|ffjd|[ncf]ezc)(114000|120000)',name)
    assert m
    arm,n=m.groups()
    fresh=arm.endswith('ezc')
    assert not (arm[-1]=='z' and n=='120000' or fresh and n=='114000')
    if fresh:
        seed=102
        u=2000
        host='j' if arm[0]=='c' else 'h'
    else:
        seed=96
        u=1000 if arm[-1]=='z' else 7000
        host=arm[2]
    pref=PAIRS[host]+'CleanRows'+arm+'GrowplainS'+str(seed)+'U'+str(u)
    record=json.loads((root/STAGE/(name+'.json')).read_bytes())
    assert set(record)=={'name','sha','path','adam','lock','level','rfile','risk'}
    assert record['name']==name and all(re.fullmatch('[a-f0-9]{64}',record[k]) for k in ('sha','lock','risk'))
    assert record['adam']==20*(int(n)+1) and 0<=record['level']<=1
    assert re.fullmatch(pref+r'/logs/rsl_rl/nist/[0-9_-]+_five_4096_0/model_'+n+r'\.pt',record['path'])
    if fresh:
        assert record['rfile']=='training/teach146/Teach'+arm[0]+'cRisk.pt'
    else:
        assert record['rfile']==RFILE and record['risk']==RISK
        grid=root/'training/bridge141/grid.json'
        assert digest(grid)=='8d7bdf25d9a153318e6cf3e0bbc0f64938454feaa90ef48f170ac11374ca28d5'
        g=json.loads(grid.read_bytes())
        assert g['old']==ORIGINAL and g['risk']==RISK and g['dev']==list(DEV)
        assert record['level'] in g['levels']
    for k in ('path','rfile'):
        p=root/record[k]
        assert p.is_file() and not p.is_symlink() and root in p.resolve().parents
    return record


def location(root,name,code,seed,card):
    assert seed in TEST and card==CARDS[TEST.index(seed)]
    if name=='base':
        assert code=='old'
    else:
        assert re.fullmatch('[a-z]{4}[0-9]{6}',name) and code in ('new','high')
    return root/STAGE/name/code/(str(seed)+card)


def authorize(root,name,code,seed,card):
    out=location(root,name,code,seed,card)
    mark=source(root,name)
    spec=dict(name=name,code=code,seed=seed,card=card,old=ORIGINAL,new=mark['sha'],
              source=EVAL,bank=BANKS[seed],risk=mark['risk'],version=VERSION,factor=0.4,
              lock=mark.get('lock','-'))
    return out,dict(old=1.,new=-1.,high=mark.get('level',0.))[code],spec
