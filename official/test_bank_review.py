"""Small artificial records exercise global indexing, source checks and five-bank accounting."""
from pathlib import Path
import contextlib,hashlib,tempfile
import torch
import bank_review as b


def sample(root,bid,*,delta=0,device=None,version='a',n=8):
    key=f'f{bid}d1a'
    raw=root/'case120band'/(key+'.pt')
    name=f'five-band120{key}-8741'
    g=bid+1
    text=[f'MECH_DEVICE NVIDIA GeForce RTX 4090{" D" if bid else ""}, 24000, 50, 0']
    engine=['SOLVE_ENGINE d 1 1 0 8192 [533504, 533504]','SOLVE_CONTACTS 5000000 90000000 0']
    text+=engine
    rows=[]
    for j in range(8*bid,8*bid+n):
        rows.append(dict(j=j,draw=121600+j+delta,path=torch.zeros(5),y=torch.zeros((1,2),dtype=torch.bool)))
        text.append(f'SOLVE_BATCH {j} {b.SEEDS[bid]} {j%8} 5 [0, 0]')
    eng=dict(engine=b.ENGINE,solver=True,skip=True,capacity=90000000,rigid=5000000,sort=False,bit=8192,mask=[533504,533504])
    f=dict(collector=b.CAPTURE,model=b.MODEL,pins=b.PINS,phase='f'+str(bid),arm='d',rep='1',ver=version,
           initial=list(b.INITIAL),flags=list(b.KEYS),cols=list(b.COLS),aux=list(b.AUX),rows=rows,engine=eng,
           ordinal=g,device=device or 'NVIDIA GeForce RTX 4090'+(' D' if bid else ''))
    torch.save(f,raw)
    h=hashlib.sha256(raw.read_bytes()).hexdigest()
    text+=engine+[f'MECH_SAVED f{bid} 8 {h}',f'MECH_FINISH {name} {h}',f'EVAL_VERIFIED {name} {g}']
    (root/(name+'.log')).write_text('\n'.join(text)+'\n')


def refuse(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('Accepted incorrect bank metadata')


def test_bank():
    with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
        root=Path(d)
        (root/'case120band').mkdir()
        for i in range(5):
            for changes in (dict(delta=1),dict(device='dummy'),dict(version='b'),dict(n=7)):
                sample(root,i,**changes)
                refuse(lambda:b.bank(root,i,'d','1','a'))
            sample(root,i)
            x,t=b.bank(root,i,'d','1','a')
            assert len(x)==8 and t['ordinal']==i+1
        x,t=b.pick(root,'formal','d','1','aaaaa')
        assert [a['j'] for a in x]==list(range(40)) and len(t['parts'])==5
        refuse(lambda:b.pick(root,'formal','d','1','aaaa'))
        refuse(lambda:b.pick(root,'pilot','d','1','aaaaa'))


if __name__=='__main__':
    test_bank()
    print('Verified all five global ranges and 22 negative controls')
