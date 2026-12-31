"""Minimal pair plot inputs for a recovery and a time-out despite upward movement."""
from lift_motion import BASE,collect,original,SEEDS,value,extract,tracks,run_motion
from lift_rest import sha
from pathlib import Path
import numpy as np
import json,sys,torch


def main(root):
    assert sha(BASE/'lift120.json')=='c7f3cb20af42597af68121dba95320635ea5977a0869bc9e9c7b15d09cf03b92'
    rows=json.loads((BASE/'lift120.json').read_text())['rows']
    a=json.loads((BASE/'timeout120.json').read_bytes())
    path=root/'case120ease/formala.pt'
    assert sha(path)==a['source']['repeated']
    z,receipt=collect(root)
    assert value(receipt)==a['source']['official']
    idx=original(z)
    tape=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    cols={(v['block'],v['seed']-v['block'],v['m']):v for v in tape['rows']}
    assert len(cols)==120
    result={}
    for code in (363,97,152):
        (j,i,t),=[k for k,v in idx.items() if v['number']==code]
        row,=[x for x in rows if x['case']==code]
        matching=[]
        for arm,mode in [(1,0),(3,2),(2,4)]:
            src=cols[SEEDS[j],i,mode]
            ini,p=extract(src,t,'ease')
            q,g,root,hand=tracks(p)
            ref=row['runs'][arm]
            assert value(dict(code=ref['code'],**run_motion(p,ini)))==ref
            matching.append(dict(code=ref['code'],first_z=ini[12]*1000.,z=root[:,2],hand=hand[:,2],
                                 g=g,q=q,peak=p[:,7],joint=ref['rise'][2]))
        assert matching[0]['code']==4 and matching[2]['code']==(0 if code==97 else 4)
        assert matching[1]['code']==(0 if code==363 else 4)
        result[str(code)]=matching
    return value(dict(series=result,proof=a['source']['repeated'],pipeline=sha(Path(__file__))))


if __name__=='__main__':
    torch.set_num_threads(2)
    d=main(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(d,f,allow_nan=False,separators=(',',':'),sort_keys=True)
        f.write('\n')
    for k,u in d['series'].items():
        print(k,[min(x['g'])for x in u])
