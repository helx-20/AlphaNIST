"""Regenerate the natural-fork audit from the GP72 prefix and a verified training pin."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import reach_review
from renew_build import build as training

TRAIN='2d4cb6bfcc661f010897c64767e0444784116ff6'


PRICE_TRAIN='9b6825bbaf63c3c61d959848db41dc84a55eb123'


def files(pin,tag):
    assert tag in ('duration','head','price')
    repo=Path(__file__).resolve().parents[1]
    result=training(repo,pin,tag,tag,20,False)
    assert result['rule']==result['tag']==tag
    data={k:b.decode() for k,b in reach_review.files(pin).items()}
    del data['test_more_state.py']

    def change(k,a,b,num=1):
        assert data[k].count(a)==num,(k,a,data[k].count(a))
        data[k]=data[k].replace(a,b)

    state='more_state.py'
    change(state,reach_review.OPEN_TRAIN,PRICE_TRAIN if tag=='price' else TRAIN)
    change(state,'from temporal_rank import metadata',
           'from renew_plan import RULE,LIMIT,TAG\nfrom renew_rank import FIT,CENTER')
    change(state,'Search{name.capitalize()}','Renew{TAG.capitalize()}')
    change(state,"            timing=metadata('softtime')","            assert RULE==TAG and LIMIT==20")
    change(state,'LIGHT_TREE {s} {banner(8,50)}','RENEW_TREE {s} {TAG} {RULE} {LIMIT} 8')
    change(state,"assert lines.count(f\"TEMPORAL {s} softtime {timing['model']} {timing['calibration']}\")==1",
           "assert lines.count(f'RENEW_FIT {RULE} {FIT} {CENTER}')==2")
    change(state,'return dict(stem=tag,age=age','return dict(rule=RULE,fit=FIT,center=CENTER,limit=LIMIT,stem=tag,age=age')
    change(state,'assert pilot[\'stem\']==',"assert pilot['rule']==RULE and pilot['fit']==FIT and pilot['center']==CENTER\n        assert pilot['stem']==")
    change('more_transfer.py',"'reach76'","'renew76"+tag+"'")

    audit='more_audit.py'
    change(audit,"Trial('growplain',74,UPDATES)","Trial('growtree',74,UPDATES)")
    change(audit,"cuts=[series[s][points[-1]][3] for s in SEEDS]","cuts=[0,0]")
    change(audit,"assert sum(row[-1] for row in r['branches']['by_task'])==cuts[j]",
           "assert r['branches']['copies']==r['branches']['skipped'] and r['branches']['copies']>0")
    change(audit,"    return data","""    from renew_check import align
    data['restart']=align(data)
    return data""")
    file='global_audit.py'
    first=data[file].index("        meta=metadata('softtime')")
    end=data[file].index("        for u,v in trace.items():",first)
    data[file]=data[file][:first]+"""        from renew_plan import RULE,LIMIT
        assert (forks['rule'],forks['limit'])==(RULE,LIMIT)
        assert lines.count(f"CAUSE_START {seed} {cause} safety")==1
        rows=forks['rows'].numpy()
        saved.update(tree=digest(tree))
"""+data[file][end:]
    file='global_replay.py'
    first=data[file].index('def reconstruct(')
    end=data[file].index('def replay(',first)
    data[file]=data[file][:first]+data[file][end:]
    change(file,'transfers=Transfers(tape,forks,steps,50 if series is None else series.get(\'quota\',50))',
           'from renew_check import Fresh\n        transfers=Fresh(tape,forks,steps,at,cut)')
    change(file,'assert qty.max()<=(4 if tree else 1)','assert qty.max()<=2 and tree')
    change(file,'assert ((billed<=12)|((billed==16)&(qty==1))).all()','assert (billed<=12).all()')
    data['renew_check.py']=Path(__file__).with_name('renew_check.py').read_text()
    if tag=='price':
        check='renew_check.py'
        change(check,'pred[:,0]*w.astype(np.float64)**2/np.maximum(8.,pred[:,1])',
               'np.maximum(0.,pred[:,0]*w.astype(np.float64)**2-89.64052278119091*pred[:,1])')
        change(check,'wish=min(LIMIT,len(active))',
               'wish=min(LIMIT,int((self.scores[i,active]>0).sum()))')
        change(check,'assert np.array_equal(src,ranked)',
               'assert np.array_equal(src,ranked) and (self.scores[i,src]>0).all()')
    for k,v in data.items():
        ast.parse(v,filename=k)
    return {k:v.encode() for k,v in data.items()}


def build(dest,pin,tag,create):
    body=files(pin,tag)
    if create:
        dest.mkdir()
        for name,data in body.items():
            with (dest/name).open('xb') as f:
                f.write(data)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==5 and sys.argv[-1] in ('check','create')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]=='create'),indent=2))
