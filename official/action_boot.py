"""Forecast vs realized clean completion for an independent calibration panel."""
from hashlib import sha256
from pathlib import Path
import os
import sys

SOURCE='93b5aa36efb560f94b4f2ada69fb787663d7bb4bb51c25b9481b7c62f622cabc'
CAPTURE="""
        if k in (383,415):
            from fork_head import representation
            x=torch.cat([obs['policy'],obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)],1)
            age=raw.episode_length_buf
            risk=representation(head[0]['model'],x,age*0,age)[:,258]
            for row in ctrl.start[-4:]:
                assert row['t']//32==k//32 and 'boundary' not in row
                row['boundary']=risk[row['lanes'].to(risk.device)].cpu()
                row['left']=k+1-row['t']
"""


def material(src):
    assert sha256(src).hexdigest()==SOURCE
    text=src.decode()
    for a,b in [('(0, 1, 1, 1, 1, 4, 8, 0)','(8, 8, 8, 8, 8, 8, 8, 8)'),
                ("('learned', 'risk', 'random', 'middle')","('middle',)"),
                ('        copier.restore(terminal)','        copier.restore(terminal)'+CAPTURE)]:
        assert text.count(a)==1
        text=text.replace(a,b)
    return compile(text,'action_boot_compiled.py','exec')


def measure(runner,trial):
    code=material(Path(__file__).with_name('action_probe.py').read_bytes())
    scope={'__name__':'action_boot_compiled'}
    exec(code,scope)
    return scope['measure'](runner,trial)


if __name__=='__main__':
    fp=Path(os.environ['A'])/'train.py'
    body=fp.read_text()
    st='    finish = install(self, factor)\n    original(self, **kwargs)\n    finish()'
    assert body.count(st)==1
    sys.argv[0]=str(fp)
    code=compile(body.replace(st,'    from action_boot import measure\n    measure(self,trial)'),str(fp),'exec')
    exec(code,dict(__name__='__main__',__file__=str(fp)))
