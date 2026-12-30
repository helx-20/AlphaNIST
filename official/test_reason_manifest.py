"""Exercise both native panel formats using real four-model, five-bank trials."""
from copy import deepcopy
import json,sys,tempfile
from pathlib import Path
import numpy as np
from reason_manifest import seal,verify_reasons
import force_panel as f
import boost_panel,four_panel


def exercise(root,age):
    src=f.report(f'forcePoint{age}.json')
    codes=['M','MR','C','CR']
    names=[f.at(age,c)[0] for c in ('M','MR','C','CR')]
    rows=[]
    record=[]
    for r in src['records']:
        item=deepcopy(r)
        item['models']={k:r['models'][k] for k in names}
        item['logs']={k:r['logs'][k] for k in names}
        record.append(item)
        out=[]
        for key in names:
            p=root/'fiveBanks'/str(r['seed'])/(key+'.json')
            assert f.digest(p)==item['models'][key]['record']
            trials=json.loads(p.read_bytes())['trials']
            assert len(trials)==8 and all(w['flags']==f.FLAGS for w in trials)
            out.append(f.batch(f.types(np.stack([w['outcome'] for w in trials]),np.stack([w['length'] for w in trials]))))
        rows.append(out)
    block=np.stack(rows,axis=1)
    assert block.shape==(4,5,5,4096)
    for panel in (boost_panel,four_panel):
        stats=panel.tables(block)
        data=dict(at=age*1000,banks=panel.BANKS,slots=37530,manifest=f.STAMP,trials=102400,
                  records=record,tasks=f.TASKS,training={c:src['training'][n] for c,n in zip(panel.ARMS,names,strict=True)},**stats)
        doc=seal(data,panel.ARMS,names)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp).resolve()/'point.json'
            path.write_text(json.dumps(doc,allow_nan=False))
            again=verify_reasons(f.report(str(path)))
            assert again==json.loads(json.dumps(doc))
        for m,c,n in zip(panel.ARMS,codes,names,strict=True):
            assert again['counts'][m]==src['reasons']['counts'][c]
            assert again['totals'][n]==src['totals'][n]
        for k in ('codes','ends','order','banks','counts','by_bank','totals','training'):
            broken=deepcopy(again)
            if k in ('counts','by_bank'):
                broken[k][panel.ARMS[0]][0][0]+=1
            elif k in ('training','totals'):
                broken[k][next(iter(broken[k]))]['sha']='0'*64
            else:
                broken[k].reverse()
            try:
                verify_reasons(broken)
            except AssertionError:
                pass
            else:
                raise AssertionError(k)
        print(age,panel.__name__,'raw records, six outcomes, reload and eight corruptions OK')


if __name__=='__main__':
    for a in (86,88):
        exercise(Path(sys.argv[1]),a)
