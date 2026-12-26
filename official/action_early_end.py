"""Reconstruct first terminal causes without guessing a particular safety trigger."""
import sys
import json
from pathlib import Path
import torch
from action_samples import NAMES,PANEL,SOURCE,ACTOR,TABLE,MODES,digest,read


def table(jobs):
    path=Path('probeSamples85.json')
    src=json.loads(path.read_bytes())
    detail=json.loads(Path('probeNull85.json').read_bytes())
    assert digest(path)==detail['source']
    assert (src['actor'],src['table'],src['source'])==(ACTOR,TABLE,SOURCE)
    assert len(src['blocks'])==384
    counts=torch.zeros(4,5,4,3,3,3,dtype=torch.long)
    rare=[]
    for j,(r,b) in enumerate(zip(src['blocks'],detail['blocks'],strict=True)):
        home=jobs/('Act85v1'+NAMES[j//96])/PANEL
        i=r['index']
        assert i==30100+j==b['index'] and r['mode']==b['mode']==MODES[j%4]
        local=torch.zeros(5,4,3,3,3,dtype=torch.long)
        for rank,(h,f,n) in enumerate(r['raw']):
            hdr=home/f'block-{i}-{rank}.json'
            assert digest(hdr)==h and json.loads(hdr.read_bytes())['file']==f
            pack=read(home/f'fit-{i}-{rank}.pt',f)
            get=lambda k:torch.cat([e[k] for e in pack['events']])
            width=get('width')
            assert len(width)==n
            s=pack['steps'][:,:2]
            labels=pack['outcome'][:,:2]
            task=get('task')
            t=s.amin(1)
            order=(s[:,0]-s[:,1]).sign()+1
            which=(t>1).long()+(t>8).long()+(t>32).long()
            keys=((((task.long()*4+which)*3+order)*3+labels[:,0])*3+labels[:,1])
            local+=torch.bincount(keys[width==0],minlength=local.numel()).reshape_as(local)
            idx=torch.where((width==0)&(t==1)&((labels[:,0]==0)!=(labels[:,1]==0)))[0]
            if len(idx):
                controls=get('act')
                assert torch.equal(controls[idx,0],controls[idx,1])
                ages=get('ages')
                for ix in idx.tolist():
                    rare.append(dict(index=i,rank=rank,item=ix,task=int(task[ix]),
                                     age=int(ages[ix]),steps=s[ix].tolist(),outcome=labels[ix].tolist()))
        assert local.sum((1,2,3,4)).tolist()==[z[0] for z in b['counts']]
        flips=local[:,:,:,0,1:].sum((2,3))+local[:,:,:,1:,0].sum((2,3))
        assert flips.cumsum(1).tolist()==[[z[14],z[15],z[16],z[1]] for z in b['counts']]
        counts[j%4]+=local
    assert len(rare)==8
    return dict(source=digest(path),null=digest(Path('probeNull85.json')),modes=MODES,
                axes=['mode','task','first_end_1_2to8_9to32_33plus','earlier_A_equal_B','A','B'],
                labels=['clean','unsafe','timeout'],counts=counts.tolist(),first=rare)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(table(Path(sys.argv[1])),separators=(',',':'),allow_nan=False))
