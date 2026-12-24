"""Check first strictly later resets, censoring, prefix costs and pinned sources."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from renew_build import build as training
from renew_review import build


def main():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        for rule in ('duration','head'):
            pin=Path(tmp)/rule
            dest=Path(tmp)/('audit'+rule)
            training(repo,pin,rule,rule,20,True)
            assert build(dest,pin,rule,True)==build(dest,pin,rule,False)
            subprocess.run([sys.executable,'-B','-c',"""
import sys
sys.path.insert(1,sys.argv[1])
import numpy as np
from renew_check import lengths,describe
from more_state import ident
from more_audit import check_runtime
check_runtime()
assert ident('growtree',72036)==('Renew'+sys.argv[2].capitalize()+'S74U36',36,'tree')
at=np.array([0,1,2,3,4,5,4096*24+2,4096*30+1,4096*64+2])
t=np.array([24,24,24])
lanes=np.array([2,1,5])
d,k=lengths(at,64,t,lanes)
assert d.tolist()==[40,6,40] and k.tolist()==[True,True,False]
r=describe(at,64,t,lanes)
assert r['steps']==86 and r['same_block']==22 and r['censored']==1
assert r['steps_past_block']==64
""",str(pin),rule],cwd=dest,check=True)
    print('paired GP72 audit, strictly later resets, physical costs and censoring passed')


if __name__=='__main__':
    main()
