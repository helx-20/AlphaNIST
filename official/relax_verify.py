"""Build and check isolated variants of the existing end-to-end auditors for arm D."""
import ast
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import sys

PIN={
    'finish_state':'9301602df085f715fb641ad63fd0c3a8e2caf8ff72a173845bc6328908e7e377',
    'finish_release':'747ec6916cbc680b3f5bbcd6c4da72171257665ea75939f84df00ea883b00e7e',
    'finish_audit':'815ff799122e1b3413ef73b8d12dcde799a31bfd2d19c660fec71f6f78e66df1',
    'grow_loss_replay':'2fd1c9bbc9714506a11e00ac6c0b9ac98fb51dc534e46a0ec31f5c447a142689',
}
TRAIN='e14832e5a4235cf13ce87e4569d3a9efb32facce'


def source(name):
    data=Path(find_spec(name).origin).read_bytes()
    assert sha256(data).hexdigest()==PIN[name]
    return data.decode()


def edit(name,pairs):
    text=source(name)
    for a,b in pairs:
        assert text.count(a)==1,(name,a)
        text=text.replace(a,b)
    ast.parse(text)
    return text.encode()


def scripts():
    lock=('from finish_lock import','from relax_lock import')
    state=('from finish_state import','from relaxed_state import')
    out={}
    out['relaxed_state.py']=edit('finish_state',[lock,
        ('04b39449925eb8f06f857f711e446b027dc271d7',TRAIN),
        ('    initial=[]',"""    assert sorted(rows('RELAX_SAVED'))==[f'RELAX_SAVED {s} {ticks} {n}' for s in SEEDS]
    initial=[]"""),
        ('return dict(stem=tag,method=name,arm=arm,code=code,','return dict(loss_rule="sqrt-split",stem=tag,method=name,arm=arm,code=code,')])
    out['relaxed_release.py']=edit('finish_release',[lock,state,
        ("study='finish65'","study='relaxed65'"),
        ('    agree(smoke,proof)',"""    from relax_evidence import check
    for report in (smoke,proof):
        check(report)
    agree(smoke,proof)"""),
        ("'risk','anchors','arm','source'","'risk','anchors','arm','source','loss_rule'")])
    out['relaxed_audit.py']=edit('finish_audit',[lock,state,
        ('    return data',"""    from relax_evidence import audit
    return audit(root,data,tasks.numpy(),p.numpy())""")])
    out['relaxed_replay.py']=edit('grow_loss_replay',[
        ('def worker(root,d,report,row,tasks,p):','def worker(root,d,report,row,tasks,p,actual):'),
        ('        group=int(start>=d',"""        assert np.array_equal(w1,actual[start//32]),start
        group=int(start>=d""")])
    # The original two-arm CLI uses the baseline witness. This variant has its own entry point.
    out['relaxed_replay.py']=out['relaxed_replay.py'].split(b'def run(root,n,i):')[0]
    return out


def build(folder,create):
    files=scripts()
    if create:
        folder.mkdir()
        for name,raw in files.items():
            with (folder/name).open('xb') as f:
                f.write(raw)
    assert set(files)=={f.name for f in folder.glob('*.py')}
    for k,v in files.items():
        assert (folder/k).read_bytes()==v
    return sha256(b''.join(files.values())).hexdigest()


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(build(Path(sys.argv[1]),sys.argv[2]=='create'))
