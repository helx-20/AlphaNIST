"""Check recursive imports, file changes, shadowing and auxiliary data."""
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime_code import dependencies, verify, ROOTS


def test():
    with TemporaryDirectory() as name:
        folder=Path(name)
        for k in ROOTS:
            (folder/k).write_text('from model import read\nimport torch\n')
        (folder/'model.py').write_text('def read():\n    import temporal_rank\n')
        (folder/'temporal_rank.py').write_text('import model as m\n')
        (folder/'timingCalibration53.json').write_text('{}')
        (folder/'unrelated.py').write_text('import x')
        files=dependencies([p.name for p in folder.iterdir()],lambda k:(folder/k).read_bytes())
        data=dict(commit='a'*40,roots=list(ROOTS),files=files)
        assert verify(folder,data)==len(ROOTS)+3
        for k in ('torch.py','train.py','model.py','timingCalibration53.json'):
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
        assert verify(folder,data)==len(ROOTS)+3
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
    print('RUNTIME_CODE_OK')


if __name__=='__main__':
    test()
