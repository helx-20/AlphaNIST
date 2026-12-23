"""Create two isolated restart trees. Only their coefficient and output stem differ."""
import json
from pathlib import Path
import sys

from entropy_code import REV,CONFIG,snapshot,stamp,VERSIONS


PATCH=('extension_source.py','joint_compare.py','light_report.py','risk_start.py','search_trial.py','train.py')


def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


def update(name,src,arm):
    if name=='extension_source.py':
        src=Path(__file__).with_name('tail_source.py').read_text()
    elif name=='joint_compare.py':
        src=change(src,'offset in (0,1000)','offset in (0,1000,5000)')
    elif name=='light_report.py':
        src=change(src,"stamp=digest(root.parent/'search45/wave1/choice.json')",
                   "stamp=digest(Path('entropyPair5000.json'))")
    elif name=='risk_start.py':
        src=change(src,"os.getenv('NIST_LIGHT_OFFSET')=='1000'","os.getenv('NIST_LIGHT_OFFSET')=='5000'")
    elif name=='search_trial.py':
        assert stamp(src.encode())==CONFIG
        src=change(src,"self.offset==1000 and self.name in ('ordinary','split','mean')",
                   "self.offset==5000 and self.name=='ordinary'")
        src=change(src,'((68,5000),(974,36))','((680,1000),(980,36))')
        for prop,expr in (('entropy','0.' if arm=='zero' else '.006'),
                          ('control','self'),('stem','f"Tail'+arm.capitalize()+'S{self.first}U{self.updates}"')):
            key=f'    def {prop}(self):\n'
            src=change(src,key,key+f'        if self.offset==5000:\n            return {expr}\n')
    elif name=='train.py':
        src=change(src,'self.current_learning_iteration==54001','self.current_learning_iteration==58001')
    else:
        raise AssertionError(name)
    compile(src,name,'exec')
    return src.encode()


def build(folder,create=False):
    source=snapshot(Path(__file__).resolve().parents[1])
    assert all(k in source for k in PATCH)
    if create:
        folder.mkdir(exist_ok=False)
    records={}
    for arm in VERSIONS:
        files={k:update(k,v.decode(),arm) if k in PATCH else v for k,v in source.items()}
        assert tuple(sorted(k for k,v in files.items() if v!=source[k]))==PATCH
        dest=folder/arm
        manifest={}
        for key,value in files.items():
            p=dest/key
            assert p.resolve().is_relative_to(dest.resolve())
            if create:
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as stream:
                    stream.write(value)
            assert not p.is_symlink() and p.read_bytes()==value
            manifest[key]=stamp(value)
        assert set(manifest)=={str(p.relative_to(dest)) for p in dest.rglob('*.py')}
        records[arm]=manifest
    differences=[k for k,v in records['zero'].items() if v!=records['bonus'][k]]
    assert differences==['search_trial.py']
    a,b=[(folder/arm/'search_trial.py').read_text() for arm in VERSIONS]
    assert change(change(b,'TailBonus','TailZero'),'            return .006\n','            return 0.\n')==a
    return dict(base=REV,files=len(source),common_edits=list(PATCH),difference=differences,
                versions={k:dict(tree=stamp(json.dumps(m,sort_keys=True).encode()),
                                 trial=m['search_trial.py']) for k,m in records.items()},
                train=records['zero']['train.py'],ppo=records['zero']['weighted_ppo.py'],
                reset=records['zero']['target_training.py'],parent=records['zero']['extension_source.py'])


if __name__=='__main__':
    _,folder,action=sys.argv
    assert action in ('build','check')
    print(json.dumps(build(Path(folder),action=='build'),indent=2))
