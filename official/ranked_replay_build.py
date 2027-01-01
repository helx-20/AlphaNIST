"""Assemble a frozen-actor replay experiment against the pinned native 113k runner."""
from pathlib import Path
from hashlib import sha256
import sys
from clean_high import sealed
BASE='0a83372b83d23e94f722738aff648c7fd719df1f8079cc62b93dd8a88ef9f231'
WIDE='364ad64d33cf25bb417ac729b6cf765486d6cf5816d0adc110543f715a005a2f'
NATIVE='28036e54cc0870effdc0652ecab89c4c865d5c8a201e0f4e153f73e062dda214'
ACTOR='f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'


def build(w,p):
    original=sealed(w/'clean130bn','version.sha',NATIVE)
    old=sealed(w/'shadow165dx','list.sha',BASE)
    wide=sealed(w/'strata97a','list.sha',WIDE)
    keep=('clean_sample.py','clean_shadow.py','clean_entry.py','prefix_order.py')
    d={k:old[k] for k in keep}
    for k in ('global_quota.py','strata_order.py'):d[k]=wide[k]
    def edit(k,x,y,n=1):
        assert d[k].count(x)==n,(k,x,d[k].count(x))
        d[k]=d[k].replace(x,y)
    s='clean_sample.py'
    edit(s,'84k model for two','113k model for four')
    edit(s,'717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa',ACTOR)
    edit(s,'BATCHES=48','BATCHES=192')
    edit(s,'1680020','2260020',3)
    edit(s,'84001','113001')
    edit(s,'rank+80','rank+96')
    edit(s,'5.0625003495952114e-5','1.5000001440057531e-05')
    edit(s,"2 if part=='pilot' else BATCHES","4 if part=='pilot' else BATCHES",2)
    edit(s,"(800 if part=='pilot' else 900)","(1200 if part=='pilot' else 1300)")
    edit(s,'(i%2==0)','(i%4!=3)')
    edit(s,'if i%2==1 and rank==0:', 'if i%4==3 and rank==0:')
    edit(s,'from clean_double_hook import HOLD','from ranked_hook import HOLD')
    edit(s,'    law=d.p,','    assert len(d.p)==262144 and torch.equal(d.p,d.q) and (d.p>0).all()\n    law=d.p,')
    edit(s,'    part=os.environ','    valid(raw,initial=True)\n    part=os.environ')
    edit('clean_entry.py','from clean_double_hook','from ranked_hook')
    edit('clean_entry.py','Shadow130','RankedReplay',2)
    a='clean_shadow.py'
    edit(a,'from clean_double_select','from ranked_draw')
    edit(a,'from clean_double_hook','from ranked_hook')
    edit(a,'73100000+64*serial+16*rank+8*repetition','75300000+256*serial+64*rank+32*repetition')
    edit(a,'    lr=[]','    from ranked_gauge import Gauge\n    obj=Gauge(alg,ids,w)\n    lr=[]')
    edit(a,'        lr.append','        obj.moved()\n        lr.append')
    edit(a,'        r=reduce()','        r=reduce()\n        obj.reduced()')
    edit(a,'    return raw[0],lr','    return raw[0],lr,obj.read()')
    edit(a,'1680020','2260020')
    edit(a,'grad,rates=step','grad,rates,trace=step')
    edit(a,'dict(rates=rates,selection','dict(rates=rates,gauge=trace,selection')
    edit(a,'repeated,again=step','repeated,again,trace2=step')
    edit(a,"                r['matched_error']=err","""                diff=torch.tensor(trace2)-torch.tensor(r['methods']['same']['gauge'])
                assert diff.abs().max()<1.e-4
                r['gauge_gap']=float(diff.abs().max())
                r['matched_error']=err""")
    for k,v in d.items():
        compile(v,k,'exec')
        with (p/k).open('x') as f:f.write(v)
    env={'__name__':'test'}
    exec(d['clean_entry.py'],env)
    env['build'](w/'clean130bn/core/train.py')
    print('RANKED_REPLAY_BUILT',len(d),ACTOR[:8])


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
