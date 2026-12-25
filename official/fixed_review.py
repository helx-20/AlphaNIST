"""Isolate training receipts, full unbranched mass and exact fixed-table replay for both legs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_build import REPO,GATE,receipt,revision,seal
from fixed_draw import TAGS
from renew_build import RECEIPT
from sprint_gate import decision
from sprint_review import base,overlay


def review(repo,initial,measure,rev,data_files):
    tag=measure['tag']
    assert tag in TAGS and measure['shadow']==(tag==TAGS[0])
    data={k:v.decode() for k,v in initial.items()}
    integrity=(repo/'official'/'fixed_integrity.py').read_text()
    data['fixed_integrity.py']=integrity

    def change(k,a,b,num=1):
        assert data[k].count(a)==num,(k,a,data[k].count(a))
        data[k]=data[k].replace(a,b)

    audit='more_audit.py'
    state='more_state.py'
    export='more_transfer.py'
    end=76 if measure['anchors']==RECEIPT else 80
    r=measure
    if end==80:
        parent=json.loads(data_files['reach.json'])
        orig=json.loads(data_files['score_origin.json'])
        assert parent['tag']==tag and parent['gate']==measure['gate'] and parent['previous']==orig['actor']
        change(state,parent['code'],rev)
        change(state,'SEEDS=(74,75)','SEEDS=(76,77)')
        change(state,'S74U','S76U')
        change(state,'72000','76000',8)
        change(state,'72001','76001',2)
        change(state,'1440020 13369475072','1520020 14418051072')
        msg='PRICE_ORIGIN '+orig['model']+' '+parent['model']+' '+orig['table']+' '+parent['table']
        lock=f"assert RULE=='price' and TAG=='sprint' and LIMIT=={parent['limit']} and FIT=='{parent['fit']}'"
        change(state,lock,lock+f"\n            assert lines.count('{msg}')==2")
        export='more_transfer.py'
        change(export,'72036','76036',2)
        change(export,'19036','23036')
        change(export,"'renew76sprint'","'renew80sprint'")
        audit='more_audit.py'
        change(audit,RECEIPT,r['anchors'])
        change(audit,'367fbac2853316486fccba259ab07b0d1cbac3ba238f82baec15de9fc46c7f9b',r['sha']['flow_fit.py'])
        change(audit,',74,',',76,',3)
        change(audit,'age=72000+n','age=76000+n')
        change(audit,'19000,.006','23000,.006')
        change(audit,'==1440020','==1520020')
        change(audit,'454731+576000+', '454731+704000+')

    change(state,"TAG=='sprint'",f"TAG=='{tag}'")
    change(state,'from renew_plan import RULE,LIMIT,TAG',
            'from renew_plan import RULE,LIMIT,TAG,SHADOW\nfrom more_plan import GATE,FIXED\nfrom fixed_integrity import events')
    change(state,'0<=float(a[-1])<=1','float(a[-1])==0.')
    change(state,'    return dict(rule=RULE,fit=FIT,',
          """    buffers=events(lines,changes)
    assert SHADOW==(TAG=='fixedplain')
    if SHADOW:
        assert all(int(x.split()[2])==0 for x in rows('SPLIT_TOTAL'))
    if pilot is not None:
        assert pilot['fixed_gate']==GATE and pilot['fixed_tag']==TAG and pilot['fixed_law']==FIXED['law']
    return dict(fixed_gate=GATE,fixed_law=FIXED['law'],fixed_tag=TAG,buffers=buffers,rule=RULE,fit=FIT,""")
    change(export,f"'renew{end}sprint'",f"'renew{end}{tag}'")
    change(audit,'from more_state import BANK,',
           'from renew_plan import SHADOW\nfrom fixed_integrity import cache\nfrom more_state import BANK,')
    change(audit,"name='softtime' if tr.arm=='tree'", "name='softtime' if tr.arm=='tree' and not SHADOW")
    change(audit,"        del record",
           """        stream=cache(record['draw_summary'],j,data['buffers'],q.numpy())
        del record""")
    change(audit,'paths,resume=entry))','paths,resume=entry))\n        ranks[-1]["full_uniform_stream"]=stream')
    change(audit," and r['branches']['copies']>0","")
    change(audit,"assert r['branches']['cross_task']>0",
           "assert (r['branches']['cross_task']==0)==SHADOW and (r['branches']['copies']==0)==SHADOW")
    change(audit,'from renew_check import align','from fixed_integrity import local as align')
    # Draw from an independent load of the signed array. Require bitwise equality on every version.
    change('global_replay.py','    q=.5/SIZE+.5*risk/risk.sum()',
           """    from fixed_draw import prob
    from more_plan import FIXED
    q=prob(FIXED)
    assert np.array_equal(q,d['q'].numpy())""")
    change('global_replay.py','    assert qty.max()<=2 and tree',
           """    from renew_plan import SHADOW
    assert qty.max()<=(1 if SHADOW else 2) and tree
    if SHADOW:
        assert not count[[0,1,3]].any() and (fail_units==12).all()""")
    change('flow_proof.py','        r=tables[j]', '        r=tables[j]\n        assert np.array_equal(r,q)')
    k='renew_check.py'
    a=data[k].index('def align(data):')
    b=data[k].index('def lengths(',a)
    data[k]=data[k][:a]+"""from fixed_integrity import capacity
from renew_plan import SHADOW


"""+data[k][b:]
    change(k,'mean=float(u.mean()),','mean=float(u.mean()) if len(u) else None,')
    change(k,'        k=min(wish,len(fresh)//2)',
           '        k=0 if SHADOW else min(wish,len(fresh)//2)')
    change(k,'estimated_duration=float(self.choices[:,2].mean()),',
           'potential=capacity(self.budget,SHADOW),\n                    estimated_duration=float(self.choices[:,2].mean()) if len(t) else None,')
    for k,v in data.items():
        ast.parse(v,filename=k)
    return {k:v.encode() for k,v in data.items()}


def build(dest,pin,tag,end,create):
    measure=seal(REPO,pin,tag,end,False)
    code=revision(REPO,GATE)
    rev=code if end==76 else revision(REPO,receipt(tag))
    assert pin.with_suffix('.commit').read_text().strip()==rev
    items={p.name:p.read_bytes() for p in pin.glob('*.json')}
    initial=overlay(base(REPO),decision(REPO/'official'),code)
    body=review(REPO,initial,measure,rev,items)
    if create:
        dest.mkdir()
        for name,b in body.items():
            with (dest/name).open('xb') as f:
                f.write(b)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==6 and sys.argv[-1] in ('create','check')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5]=='create'),indent=2))
