"""Synthetic release checks, plus the pre-existing two control curves as a dry run."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from fixed_draw import TAGS
from fixed_panel import AGES,points,validate,statistics,label,PLAIN,FORK
from fixed_source import BANK,parse,device,release
from test_fixed_build import fixture,reject


def tag(x):
    return sha256(str(x).encode()).hexdigest()


def training(cfg):
    gate=tag(cfg)
    tr={}
    for m,a in points(AGES):
        name=label(m,a)
        k=72 if a<=76 else 76
        assert parse(name)==(k,m,a)
        parent=cfg['start'] if k==72 else tr[label(m,76)]['sha']
        first=74 if k==72 else 76
        assert [device(name,s) for s in [8741,2454000,2454100,2454200,2454300]]==[0,0,1,0,1]
        ticks=(a-k)*32000
        changes=[dict(at=t,tv=0.) for t in (64000,128000) if t<=ticks]
        buf=[dict(rank=j,tick=c['at']) for c in changes for j in (0,1)]
        info=dict(stem=f'Renew{m.capitalize()}S{first}U4000',rule='price',fixed_law=cfg['law'],
                  fixed_gate=gate,fixed_tag=m,arm='tree',bank=BANK,code='1'*40,age=a*1000,
                  parent=parent,method='growtree',solver_faults=0,ticks=ticks,changes=changes,
                  entropy_off=0,entropy_on=ticks//32,fit=cfg['fit'],limit=40,buffers=buf,
                  model=dict(sha=tag(name)),log=tag(name+'log'),actions=[],initial=[first,first+1],
                  first=[tag(k),tag(k+1)],pilot=tag((k,m)),training=[],lr=.001,center=tag(72))
        from unittest.mock import patch
        with patch('fixed_source.digest',return_value=gate):
            def apply(**delta):
                return release(k,m,a,{'actor':parent},info['code'],dict(info,**delta),cfg)
            rec=apply()
            reject(lambda:apply(stem=f'Renew{m.capitalize()}S78U4000'))
            reject(lambda:apply(fixed_tag=FORK if m==PLAIN else PLAIN))
            reject(lambda:apply(fixed_law=tag('wrong')))
            if changes:
                reject(lambda:apply(buffers=[]))
        tr[name]=dict(**rec,receipt=tag(k if k==72 else m),gate=gate)
    parents={m:tr[label(m,76)]['sha'] for m in TAGS}
    return tr,gate,parents


def sample():
    for law in ('slot','ten'):
        cfg=fixture(law)
        t,g,p=training(cfg)
        validate(t,AGES,cfg,g,p)
        for a in AGES:
            v={label(m,a):t[label(m,a)] for m in TAGS}
            validate(v,(a,),cfg,g,p if a>=77 else {})
        for field,value in [('first',[8,9]),('initial',[1,2]),('entropy_on',0),('center','bad'),
                            ('parent',cfg['start']),('fit','stale'),('receipt',t[label(PLAIN,80)]['receipt']),
                            ('fixed_law','old'),('fixed_tag',PLAIN),('limit',20),('buffers',[])]:
            v=deepcopy(t)
            v[label(FORK,80)][field]=value
            reject(lambda:validate(v,AGES,cfg,g,p))
        bad=deepcopy(t)
        bad[label(FORK,78)]['changes'][0]['tv']=1.e-10
        reject(lambda:validate(bad,AGES,cfg,g,p))
        reject(lambda:validate(t,AGES,cfg,g,{PLAIN:p[FORK],FORK:p[PLAIN]}))
    for name in ('n76fixedfork77','n80fixedplain76','n76sprint74','n80fixedfork81'):
        reject(lambda:parse(name))
    print('FIXED_PANEL_OK')


def history(root):
    from sprint_precision import previous
    series,slots,_=previous(root)
    base=json.loads(Path('sprintPrecision76.json').read_bytes())
    panel={(m,i):dict(clean=series[f,i]) for (m,f) in [(PLAIN,'plain'),(FORK,'price')] for i in AGES}
    pairs={k:dict(clean=dict(net=v)) for k,v in base['difference'].items()}
    stats=statistics(panel,slots,pairs)
    for key,v in stats['rows'].items():
        np.testing.assert_allclose(v['pp'],base['stats']['items']['price_plain_'+key]['pp'],atol=1.e-13)
        assert v['se']>0
    assert stats['defined']==11 and stats['family']==11
    print('FIXED_SLOT_DRAW_OK',stats['critical'],stats['rows']['mean'])


if __name__=='__main__':
    torch.set_num_threads(2)
    sample()
    if len(sys.argv)>1:
        history(Path(sys.argv[1]))
