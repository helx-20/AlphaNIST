"""Post-hoc effects by initial-state family and task, kept separate by test round."""
from pathlib import Path
import json
import sys

from start_groups import training, CELLS, N, TASKS, TAGS
from state_risk import digest
from tag_contribution import run as effects


SOURCES={
    'confirmHistory45':'96ceb33e410f14894749a2872b585fc3b0eff3007bf770b0420f0406f0754bcc',
    'confirmMemory53':'ab4368310e7c2952ad8c2e80a98f3b09307cf17167551bba6bfc140f06e8d0c7',
    'confirmRepeat53':'e6824ad41bcc9f89186c5f1c1fd98b9247bdeeb40da3e36c97c2676e00e8396d',
}
MATCH=('c1','m1','c2','m2')


def expose(audit):
    """Each draw includes one outstanding slot per lane, even at the last reset."""
    total=audit['all']
    rows=audit['cells']
    assert len(rows)==CELLS and total['issued']==total['done']+2*N
    assert total['steps']==2*N*32*1000
    for key in ('steps','done','issued','roots','failed','safety','early','timeout'):
        assert sum(r[key] for r in rows)==total[key]
    assert all(r['issued']>=r['done']>=r['failed']==r['roots'] for r in rows)
    return [dict(draws=r['issued'],completed=r['done'],steps=r['steps'],
                 draw_share=r['issued']/total['issued'],step_share=r['steps']/total['steps'],
                 failures=r['failed'],safety=r['safety'],early=r['early'],
                 mass=r['mass'],ess=r['ess']) for r in rows]


def one(root,key):
    path=Path(key+'.json')
    assert digest(path)==SOURCES[key]
    d=json.loads(path.read_text())
    raw=json.loads(Path(key+'Cells.json').read_text())
    test=effects(root,key,by_cell=True)
    tr=d['training']
    assert set(tr)==set(MATCH) and d['plan']['method'] in ('long','history')
    pairs=d['plan']['first_seeds']
    summaries={}
    for m in MATCH:
        a=tr[m]
        assert a['name']==('ordinary' if m[0]=='c' else d['plan']['method'])
        assert a['updates']==1000 and a['solver_faults']==0
        assert a['arm']=='control' and len(a['ranks'])==2
        for j,meta in enumerate(a['ranks']):
            assert meta['seed']==pairs[int(m[1])-1]+j
            for k in ('bank','initial','material'):
                assert meta[k]==tr['c'+m[1]]['ranks'][j][k]
        summaries[m]=expose(training(root/'target20',a))
    assert len(test['rows'])==CELLS
    for i,(x,y) in enumerate(zip(test['rows'],raw['cells'],strict=True)):
        assert (x['key'],x['task'],x['tag'])==(i,TASKS[i%5],TAGS[i//5])
        assert x['trials']==2*y['trials'] and x['net']==y['net']
        x['training']={m:summaries[m][i] for m in MATCH}
        x['by_cause']=y['change_in_failures']
    return dict(wave=d['plan']['wave'],pairs=pairs,**test)


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps({k:one(Path(sys.argv[1]),k) for k in SOURCES},indent=2,allow_nan=False))
