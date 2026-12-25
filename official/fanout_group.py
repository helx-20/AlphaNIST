"""Separate the cost of grouping from the change in estimated conditional variance."""
from fanout_measure import collect
from pathlib import Path
from hashlib import sha256
import json,sys,torch


def main(jobs,root):
    torch.set_num_threads(2)
    bands={}
    q=collect(jobs,root,bands)
    data=(root/'fanout76.json').read_bytes()
    assert (json.dumps(q,allow_nan=False,indent=1)+'\n').encode()==data
    print(json.dumps(dict(parent=sha256(data).hexdigest(),bands=bands),allow_nan=False,indent=1))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
