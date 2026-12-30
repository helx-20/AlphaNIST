"""Compare evaluator geometry columns directly to the two training bank tensors."""
from pathlib import Path
from collections import Counter
import json,sys
import torch
from material_train import fingerprint,sha,summarize,BANK,STAMP,TAGS,OTHERS

BASE=Path(__file__).resolve().parent


def review(root):
    doc=json.loads((BASE/'materialTrain120.json').read_text())
    bank=root/'target20'/'pool62'/'shared.pt'
    assert doc['bank']==sha(bank)==BANK and doc['stamp']==STAMP
    assert doc['materials']==summarize(bank)
    mats=torch.load(bank,map_location='cpu',weights_only=True)['materials']
    rows=doc['records']
    count=Counter(r['name'].split('Growplain')[0] for r in rows)
    assert len({r['name'] for r in rows})==len(rows)==23
    assert all(count[t]==6 for t in TAGS) and all(count[t]==1 for t in OTHERS)
    assert doc['starts']==sum(len(r['seeds']) for r in rows)==46
    assert doc['source_checks']==sum(r['source'] is not None for r in rows)==8
    pilot=json.loads((BASE/'matter120pilota.json').read_text())
    f=root/'case120matter'/'pilota.pt'
    assert sha(f)==pilot['source']
    d=torch.load(f,map_location='cpu',weights_only=True)
    template=mats[0]['friction'][0]
    assert template.shape==(14,3)
    for m in mats:
        assert (m['friction']==template).all()
    for j,stage in enumerate(('base','reset','end')):
        r=d[stage]
        assert r['materials'].shape==(2560,14,3)
        assert fingerprint(r['materials'])==pilot['stages'][j]['materials']['sha']
        assert (r['materials']==template).all()
        for i,x in enumerate((13,12)):
            assert torch.equal(r['coefficients'][i]['map'][:,0],r['binding'][:,x])
            assert float(template[x,0])==.75
    return dict(counts=dict(count),bank=doc['bank'],records=sha(BASE/'materialTrain120.json'),
                snapshots=pilot['source'],lanes_train=[len(x['mu']) for x in mats],lanes_eval=[2560]*3,
                first=fingerprint(template),values=template.tolist(),held=13,fixed=12)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(review(Path(sys.argv[1])),indent=2,allow_nan=False))
