"""Ensure formal and exploratory releases remain disjoint, including on disk."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

from explore_build import build,NAME
from explore_condition import CANDIDATE,FIRST,SELECTED
from explore_effect import AGES
from explore_suite import spec
from replica_metric import label
import replica_release


def reject(fun,*args):
    try:
        fun(*args)
    except (AssertionError,ValueError,KeyError,FileNotFoundError):
        return
    raise AssertionError('invalid experiment accepted')


def run():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        out=root/'release'
        a=build(out,True)
        assert a==build(out,False)
        desc=importlib.util.spec_from_file_location('history_release63',out/NAME)
        obj=importlib.util.module_from_spec(desc)
        desc.loader.exec_module(obj)
        for seed in FIRST:
            for age in AGES:
                key=label(CANDIDATE,seed,age)
                assert spec(key)==(seed,age)
                reject(spec,label(SELECTED,seed,age))
                original=replica_release.location(root,CANDIDATE,seed,age)
                extra=obj.location(root,CANDIDATE,seed,age)
                assert extra!=original and 'exploration63' in extra.parts
                reject(obj.location,root,SELECTED,seed,age)
            reject(obj.location,root,CANDIDATE,seed,54036)
        for seed in (146,148):
            reject(obj.location,root,CANDIDATE,seed,59000)
            reject(spec,label(CANDIDATE,seed,59000))
        reject(obj.condition,SELECTED,FIRST[0],59000)
        with (out/NAME).open('ab') as f:
            f.write(b'\n')
        reject(build,out,False)


if __name__=='__main__':
    run()
    print('PASS separate conditional transfer, storage and seed labels')
