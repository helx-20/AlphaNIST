"""Recheck the net selection rule against the exact no-fork and ratio starting points."""
from pathlib import Path
import sys,json
import torch
import renew_traffic as traffic
import renew_binary as binary
from renew_time import read_log

GROUPS={'plain':'SearchGrowplain','head':'RenewHead','price':'RenewPrice'}


def run(root,n,mode):
    assert n in (36,4000)
    if mode=='time':
        assert n==4000
        out={k:read_log(Path.cwd(),v+'S74U4000') for k,v in GROUPS.items()}
        assert len({v['log'] for v in out.values()})==3 and len({v['parent'] for v in out.values()})==1
        return out
    for method,stem in GROUPS.items():
        f=Path(stem+'S74U'+str(n)+'.json')
        record=json.loads(f.read_bytes())
        assert record['stem']==stem+'S74U'+str(n)
        if method!='plain':
            assert record['limit']==20 and record['arm']=='tree' and record['rule']==method
    if mode=='traffic':
        return traffic.run(root,n,methods=GROUPS,detail=True)
    assert mode=='binary'
    return binary.run(root,n,methods=GROUPS)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==4
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2,allow_nan=False))
