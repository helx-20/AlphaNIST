"""Check recursive imports, file changes, shadowing and auxiliary data."""
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime_code import dependencies, verify, ROOTS, TERMS


def test():
    with TemporaryDirectory() as name:
        folder=Path(name)
        for k in ROOTS:
            (folder/k).write_text('from model import read\nimport torch\n')
        (folder/'model.py').write_text('def read():\n    import temporal_rank\n')
        (folder/'temporal_rank.py').write_text('import model as m\nfrom score_split import State\n')
        (folder/'score_split.py').write_text('class State: pass\n')
        (folder/'scoreSweep53.json').write_text('{"k":0}')
        (folder/'timingCalibration53.json').write_text('{}')
        (folder/'unrelated.py').write_text('import x')
        files=dependencies([p.name for p in folder.iterdir()],lambda k:(folder/k).read_bytes())
        data=dict(commit='a'*40,roots=list(ROOTS),files=files)
        assert verify(folder,data)==len(ROOTS)+5
        assert 'scoreSweep53.json' in files
        bad=dict(data,files={k:v for k,v in files.items() if k!='scoreSweep53.json'})
        for k in ('torch.py','train.py','model.py','timingCalibration53.json','scoreSweep53.json'):
            f=folder/k
            content=f.read_bytes() if f.exists() else None
            f.write_bytes(b'{"a":1}' if k.endswith('json') else b'import model')
            try:
                verify(folder,data)
            except ValueError:
                pass
            else:
                raise RuntimeError('changed source accepted')
            if content is None:
                f.unlink()
            else:
                f.write_bytes(content)
        threshold=folder/'scoreSweep53.json'
        content=threshold.read_bytes()
        for record,remove in ((bad,False),(bad,True),(data,True)):
            if remove:
                threshold.unlink()
            try:
                verify(folder,record)
            except (ValueError,AssertionError):
                pass
            else:
                raise RuntimeError('missing thresholds accepted')
            if remove:
                threshold.write_bytes(content)
        assert verify(folder,data)==len(ROOTS)+5
        # Only the locally gated 54k extension is outside the 53k closure.
        ext=folder/'extension_source.py'
        ext.write_text('from unrelated import x')
        main=folder/'train.py'
        main.write_text('if trial and trial.offset:\n    from extension_source import probe')
        listing=[p.name for p in folder.iterdir()]
        def collect():
            return dependencies(listing,lambda k:(folder/k).read_bytes())
        assert ext.name not in collect()
        main.write_text('from extension_source import probe')
        try:
            collect()
        except AssertionError:
            pass
        else:
            raise RuntimeError('ungated extension accepted')
    test_package()
    print('RUNTIME_CODE_OK')


def test_package():
    with TemporaryDirectory() as name:
        root=Path(name)
        for k in ROOTS:
            (root/k).write_text('import five')
        (root/'five.py').write_text('from five_terms import peg12, peg16, rod8, rj45')
        sub=root/'five_terms'
        sub.mkdir()
        for k in TERMS:
            (root/k).write_text('from .common import ramp' if k.endswith('rj45.py') else '')
        def collect():
            return dependencies([p.relative_to(root).as_posix() for p in root.rglob('*.py')],
                                lambda k:(root/k).read_bytes())
        files=collect()
        data=dict(commit='b'*40,roots=list(ROOTS),files=files)
        assert set(files)==set(ROOTS)|{'five.py'}|TERMS
        assert verify(root,data)==len(files)

        def reject(d):
            try:
                verify(root,d)
            except (ValueError,AssertionError):
                return
            raise RuntimeError('accepted missing or changed local task package')

        bad=sub/'peg12.py'
        bad.write_text('X=0')
        reject(data)
        bad.write_text('')
        common=sub/'common.py'
        common.unlink()
        reject(data)
        reject(dict(data,files={k:v for k,v in files.items() if k!='five_terms/common.py'}))
        common.write_text('')
        sub.rename(root/'absent')
        reject(data)
        reject(dict(data,files={k:v for k,v in files.items() if k not in TERMS}))
        (root/'absent').rename(sub)
        assert verify(root,data)==len(files)


if __name__=='__main__':
    test()
