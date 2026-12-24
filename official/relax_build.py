"""Pin the exact six-arm source manifest first. Then build the two D pilots and full runs."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import finish_build
from finish_lock import TRIALS as OLD,expand as standard
from match_build import manifest,replace
from relax_lock import INTERNAL,TRIALS,expand

BASE='2f2be085160500226e4305545097d227a600a2f6143837f6b4ce6688c6b7deca'


def files(repo,doc):
    data=finish_build.files(repo,doc)
    def edit(name,*pairs):
        out=data[name].decode()
        for old,new in pairs:
            out=replace(out,old,new)
        ast.parse(out)
        data[name]=out.encode()

    # Expose the old uniform and risk-only controls for read-only internal references.
    # The actual training entry point accepts only the two new D identifiers.
    edit('grow_source.py',('PARENTS='+repr(standard(doc)),'PARENTS='+repr(expand(doc))))
    edit('five.py',(repr(OLD),repr(TRIALS)))
    edit('flow_hook.py',(repr(OLD),repr(INTERNAL)))
    edit('commit_guard.py',(repr(OLD),repr(TRIALS)),
         ("draws.record(cells,w,done & ~(success & ~fail))",
          "draws.record(cells,w,done & ~(success & ~fail),lineage)"),
         ("            target.save(ticks)\n","            target.save(ticks)\n            draws.relax.save(target.folder,ticks,int(raw.cfg.seed))\n"))
    edit('risk_draw.py',
         ("        self.cursor=0\n        self.total=0","""        from relax_loss import Relax
        self.relax=Relax(shape,storage.device)
        self.cursor=0
        self.total=0"""),
         ('def record(self,cells,w,failed):','def record(self,cells,w,failed,lineage):'),
         ('        i=self.cursor','        i=self.cursor\n        self.relax.record(i,w,lineage)'),
         ('        idx=order if self.loss else drawn',"""        assert self.loss and self.coverage is not None
        idx=order
        actual=self.relax.begin()"""),
         ('batch.loss_weight=normalized[sel].float()','batch.loss_weight=actual[sel]'),
         ('        self.total+=n*num_epochs','        self.relax.end(order,num_epochs,num_mini_batches)\n        self.total+=n*num_epochs'))
    assert 'relax_loss.py' not in data
    data['relax_loss.py']=(repo/'official'/'relax_loss.py').read_bytes()
    return data


def build(repo,dest,create):
    content=(repo/'official'/'finishParents65.json').read_bytes()
    doc=json.loads(content)
    original=finish_build.files(repo,doc)
    stamp=sha256(content).hexdigest()
    parent=dict(base=finish_build.BASE,source=finish_build.COOLED,anchors=stamp,sha=manifest(original))
    assert sha256((json.dumps(parent,indent=2)+'\n').encode()).hexdigest()==BASE
    data=files(repo,doc)
    changed={k for k in data if original.get(k)!=data[k]}
    assert changed=={'commit_guard.py','five.py','flow_hook.py','grow_source.py','risk_draw.py','relax_loss.py'}
    if create:
        dest.mkdir()
        (dest/'five_terms').mkdir()
        for file,src in data.items():
            with (dest/file).open('xb') as f:
                f.write(src)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return dict(base=BASE,anchors=stamp,changed=sorted(changed),sha=manifest(data))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(build(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
