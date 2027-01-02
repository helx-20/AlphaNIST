"""Recreate the two-bank evaluator from its original SHA-256 manifest."""
import hashlib
from pathlib import Path
import sys

PIN='049e10e746fa61fd9e09da9d42ebe62a2c64df893f95bf86199664bd21605229'
NAMES=('bridge_read.py','bridge_rules.py','high_router.py','noise_law.py','noise_route.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(target):
    pin=target/'list.sha'
    assert digest(pin)==PIN
    rows=pin.read_text().splitlines()
    assert rows==[digest(target/name)+'  '+name for name in NAMES]


def make(source,target):
    target.mkdir()
    for name in NAMES:
        data=(source/('onset_rules.py' if name=='bridge_rules.py' else name)).read_bytes()
        if name=='noise_route.py':
            assert data.count(b'GeForce RTX 4090 D')==1
            data=data.replace(b'GeForce RTX 4090 D',b'GeForce RTX 4090')
        with (target/name).open('xb') as f:
            f.write(data)
    with (target/'list.sha').open('xb') as f:
        for name in NAMES:
            f.write((digest(target/name)+'  '+name+'\n').encode())
    check(target)


if __name__=='__main__':
    make(Path(__file__).resolve().parent,Path(sys.argv[1]))
