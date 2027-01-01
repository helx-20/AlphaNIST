"""Two frozen high scores: keep the exact old weights (including embedded std), banks and GPU ids."""
import json,sys
from pathlib import Path
from statistics import NormalDist
import numpy as np
from clean_bridge import level
from clean_panel import CERT,digest,TASKS,SEEDS
from clean_pair import classes

CRITICAL=NormalDist().inv_cdf(1-.05/4)
DOC='2b06e11daebc59ca9d4b1675da5c70360f2658cd74893b07ee7ddce03b63c0fb'
RUNS=[
    {
        "key": "oldf92",
        "model": "apexGrid97/j797five92/model_92000.pt",
        "sha": "9c29403c1fee24d4ca6e50b5dea057d1e725f871d287db2966719c58455139bf",
        "old": "j797five92",
        "result": "apexGridCheck97.json",
        "signature": "9d30691bc94539c702a4b072ad27c66454b127f3fdc4bfc0505e2e523af04a95",
        "n": 102036
    },
    {
        "key": "oldn113",
        "model": "transport50/review/bend116/113000/bendw_five_4096_0/model_113000.pt",
        "sha": "f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5",
        "old": "b116bendw113",
        "result": "bendPoint113.json",
        "signature": "eae231b42647b0276a4104cba56aab4997afd248c0fb699d5404356424373596",
        "n": 101833
    }
]


def load(p,h):
    assert digest(p)==h
    return json.loads(p.read_bytes())


def original(root,j):
    v=RUNS[j]
    key=v['old']
    here=Path(__file__).parent
    report=load(here/v['result'],v['signature'])
    vals=report['totals'][key]
    assert vals['success']==v['n'] and vals['sha']==digest(root/v['model'])==v['sha']
    assert report['trials']==102400 and report['slots']==37530
    assert [p['seed'] for p in report['records']]==list(SEEDS[1:])
    if not j:
        a=load(here/'apexGrid97five.json',DOC)['models'][key]
        assert a['sha']==v['sha'] and a['multiplier']==.5
        assert a['source']=='bf8e59b874a296db42d0d5fe58ce23b8156eb13caf738e09bd864475f988ff5c'
    prev=[]
    scores=[]
    for k,r in enumerate(report['records']):
        assert r['logs'][key]['gpu']==([0,0,1,0,1][k] if j else 1)
        rec=r['models'][key]
        assert rec['sha']==v['sha']
        src=root/'fiveBanks'/str(r['seed'])/(key+'.json')
        d=load(src,rec['record'])
        assert d['bank']==r['bank'] and (d['horizon_steps'],d['quick_per_task'])==(375,4096)
        rows=d['trials']
        assert len(rows)==len(r['initial'])==8
        for l,t in enumerate(rows):
            assert t['initial']==r['initial'][l] and t['sha']==v['sha'] and t['seed']==r['seed']+l
            assert t['excluded']==0 and t['factor']==.9
        ids=np.asarray([t['slots'] for t in rows])
        assert ids.shape==(8,2560) and ids.min()>=0 and ids.max()<8192
        prev.append(len(np.unique(ids)))
        flags=np.asarray([t['outcome'] for t in rows])
        y=classes(flags.reshape(-1,5))
        assert int((y==0).sum())==rec['success']
        scores.append(np.bincount(y,minlength=4))
    z=np.sum(scores,axis=0)
    assert sum(prev)==37530 and z.sum()==102400 and z[0]==v['n']
    return report,z


def one(root,j):
    report,z=original(root,j)
    spec=RUNS[j]
    screen=load(root/'screen130/v1/screen130.json',CERT)
    # A multiplier of 1 means no additional scaling of the archived test weights.
    x=level(root,{},report,screen,spec['old'],spec['key'],1.,spec['sha'],CRITICAL)
    assert all(c['node']=='original' and int(c['after'])==c['before'] for c in x['records'])
    assert np.array_equal(np.sum(x['total'],axis=1),z)
    assert x['slots']==37528
    x['relative_to_training']=.5 if j==0 else 1.
    x['previous_summary']=spec['signature']
    return x


def main(root):
    return dict(screen=CERT,tasks=TASKS,critical=CRITICAL,rows=[one(root,j) for j in range(2)])


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),allow_nan=False,indent=2))
