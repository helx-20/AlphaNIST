"""Numerical round-trip of all reported measures, with deliberate label/index corruption."""
import tempfile
from pathlib import Path
import json
import numpy as np
import law_stats, pick_stats
from replay_note import result,SETS

rng=np.random.default_rng(307)
for label,stats in [('law',law_stats),('pick',pick_stats)]:
    ident,pairs,_a,_b=SETS[label]
    m=len(stats.ARMS)
    x=rng.normal(size=(96,3,m,21))+.5
    x*=np.linspace(1.,.6,m)[None,None,:,None]
    z=rng.random((96,2,m))
    table='bdcda13a910266769eba1949924ddc193a27c7e810556fc1c8286315c2697889'
    tables={"P":table,"X":"e3965024c73b8454d884b31b42ef0463ec0a674d0fd824f17c4d8267d00eee73","S":"dcccf65fe6dca849c406166d8a87463ff21d4b04906f3552b792e3fcc1019319"}
    start=ident*10000+1000
    rows=[]
    for i,(v,extra) in enumerate(zip(x,z,strict=True)):
        pools=[dict(initial=i*2+r,features=i*2+r,sd=1.,predicted={k:1. for k in stats.ARMS}) for r in range(2)]
        cards=[{k:dict(table=tables[k] if m==3 else table,first_rng=p['initial'],mode=k,initial=p['initial'],
                      segment=[32*4096,2024,100,12],count=[0,2136,2024,100,12],after=100.,expected_fail=104.,
                      gradient=dict(mass=131072.,std=.1,mean=.0001,failure=112),qmin=.13,qmax=.51,max_weight=2.1)
                    for k in stats.ARMS} for p in pools]
        rows.append(dict(index=start+i,vector=i,shuffle=extra[0].tolist(),order=extra[1].tolist(),cards=cards,pools=pools,
                      self=(v@v.transpose(0,2,1)).tolist(),other=(v@(x.sum(0)-v).transpose(0,2,1)).tolist()))
    data=dict(network='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a',
               actor='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa',
               target='c46504736b4099bf929691c3fd2200341b2c68682b52280980d0911505b262f4',
               methods=stats.ARMS,tables=tables,table=table,size=1749136,offset=0,part='formal',rows=rows,labels=['sweep','first','update'])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        a=root/f'{label}Gram{ident}formal.json'
        b=root/f'{label}Gram{ident}pilot.json'
        c=root/f'{label}Results{ident}.json'
        a.write_text(json.dumps(data))
        b.write_text(json.dumps(dict(data,part='pilot',rows=[dict(index=start-1),dict(index=start-2)])))
        out=stats.analyze(a)
        c.write_text(json.dumps(out))
        text=result(root,label)
        assert text.count('\n| --- ')==4 and '未估出' not in text and len(out['items'])==len(pairs)*20
        assert all(name.replace('_',' 对 ') in text for name in pairs)
        assert 'C 对 W' in text if m==4 else 'S 对 P' in text
        out['items'][pairs[0]+'_mini_error']['point']+=.003
        c.write_text(json.dumps(out))
        try:
            result(root,label)
        except AssertionError:
            pass
        else:
            raise AssertionError('corrupt estimate')
        print(label,len(out['items']),len(text),'all point estimates and interval endpoints verified')
