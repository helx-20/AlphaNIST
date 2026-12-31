"""Verify the reader also enters its file and clock checks before the trajectory checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import torch
import command_review as cr


def test():
    mode='o'
    phase='f1'
    code='f1o1a'
    label='five-cmd120'+code+'-8741'
    tick=cr.timings('a')[1]
    board='NVIDIA GeForce RTX 4090 D'
    engine=dict(engine=cr.ENGINE,solver=False,sort=False,skip=False,solver_dt=.00125,period=.01,decimation=0,
                capacity=90000000,rigid=5000000,bit=16,mask=[0,0])
    rows=[dict(j=j,draw=121600+j,calls=tick,path=[0],y=torch.zeros((1,6),dtype=torch.int64)) for j in range(8,16)]
    packed=dict(rows=rows,collector=cr.CAPTURE,model=cr.MODEL,pins=cr.PINS,phase=phase,arm=mode,rep='1',ver='a',
                initial=list(cr.INITIAL),flags=list(cr.KEYS),cols=list(cr.COLS),aux=list(cr.AUX),
                device=board,ordinal=2,engine=engine,reference='e'*64)
    with TemporaryDirectory() as p:
        root=Path(p)
        dest=root/'case120cmd'
        dest.mkdir()
        f=dest/(code+'.pt')
        torch.save(packed,f)
        sha=sha256(f.read_bytes()).hexdigest()
        log=root/(label+'.log')
        lines=[f'MECH_DEVICE {board},fixture']+['SOLVE_CONTACTS 5000000 90000000 0','SOLVE_ENGINE n']*2
        for j in range(8,16):
            lines.extend([f'CONTACT_TICKS {j} 1500 12000 0 0',f'SOLVE_BATCH {j} {cr.SEEDS[1]} {j-8} 1 [0, 0, 0, 0, 0, 0]'])
        lines.extend([f'MECH_SAVED {phase} 8 {sha}',f'MECH_FINISH {label} {sha}',f'EVAL_VERIFIED {label} 2'])
        src='\n'.join(lines)+'\n'
        log.write_text(src)
        # All disk operations are confined to this temporary directory.
        import contextlib
        with contextlib.chdir(root):
            b,d=cr.bank(root,1,mode,'1','a')
            assert len(b)==8 and d['source']==sha and d['reference']==packed['reference']
            for a,c in [('1500 12000','1499 12000'),('8741 2','8741 3'),(sha,'a'*64),('SOLVE_ENGINE','WRONG'),
                        ('90000000','1000'),('MECH_SAVED','missing'),('SOLVE_BATCH','wrong')]:
                assert a in src
                log.write_text(src.replace(a,c))
                try:
                    cr.bank(root,1,mode,'1','a')
                except AssertionError:
                    pass
                else:
                    raise ValueError(a)
    print('valid tape, 7 rejected metadata mismatches')


if __name__=='__main__':
    test()
