"""Add an audited twenty-position design over the sealed four-row training overlay."""
import sys
from pathlib import Path
from clean_build import build


def apply(root,out):
    build(root,out)
    def sub(f,old,new):
        file=out/f
        text=file.read_text()
        assert text.count(old)==1,old
        text=text.replace(old,new)
        compile(text,str(file),'exec')
        file.write_text(text)
    body=Path(__file__).with_name('clean_twenty.py').read_text()
    compile(body,'clean_twenty.py','exec')
    (out/'clean_twenty.py').write_text(body)
    f='risk_draw.py'
    sub(f,'''        from clean_four import resample
        assert self.loss and num_mini_batches==4 and num_epochs==5
        idx,normalized=resample(self,order,w.flatten())
        drawn=idx''','''        from clean_twenty import organize
        assert self.loss and num_mini_batches==4 and num_epochs==5
        idx,normalized=organize(self,order,w.flatten())
        assert idx.shape==(n*5,)
        drawn=idx[:n]''')
    # Exposure counts use all twenty minibatches. The archived coverage table refers to pass one.
    sub(f,'torch.stack((torch.ones_like(fail),fail),1)*num_epochs','torch.stack((torch.ones_like(fail),fail),1)')
    sub(f,'fail.sum()*num_epochs,unique,expected','fail.sum(),unique,expected*num_epochs')
    sub(f,'# Match the installed runner: reuse one index sequence across all epochs.',
        '# Exactly five passes of four minibatches, with distinct preallocated positions.')
    sub(f,'for _ in range(num_epochs):','for epoch in range(num_epochs):')
    sub(f,'sel=idx[j*n//num_mini_batches:(j+1)*n//num_mini_batches]',
        'sel=idx[epoch*n+j*n//num_mini_batches:epoch*n+(j+1)*n//num_mini_batches]')
    sub('commit_guard.py','        assert len(draws.ledger)*32==ticks',
        """        assert len(draws.ledger)*32==ticks==len(draws.all_passes)*32
        with (target.folder/f'twenty-{int(raw.cfg.seed)}.pt').open('xb') as f:
            torch.save(dict(tick=ticks,counts=torch.stack(draws.all_passes).cpu()),f)""")


if __name__=='__main__':
    apply(*map(Path,sys.argv[1:]))
