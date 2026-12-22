"""Retired replication tables. Describe task, initial-state family and slot overlap."""
from pathlib import Path
import json
import sys

import numpy as np

from search_outcomes import read
from search_scoring import batch,expected
from start_groups import TAGS,TASKS,CELLS
from state_risk import load,digest


def per_slot(labels,counts):
    """Rows lose, tie or gain in pair one. Columns have the same order for pair two."""
    assert labels.ndim==1 and labels.dtype.kind in 'iu' and (labels>=0).all()
    assert counts.shape==(len(labels),2) and np.isin(counts,[-1,0,1]).all()
    _,inv=np.unique(labels,return_inverse=True)
    net=np.stack([np.bincount(inv,weights=d) for d in counts.T],axis=1).astype(int)
    np.testing.assert_array_equal(net.sum(0),counts.sum(0))
    ix=(np.sign(net)+1)@[3,1]
    joint=np.bincount(ix,minlength=9).reshape(3,3)
    return dict(observed=len(net),signs=joint.tolist(),
                max_deficit=(-net).max(axis=0,initial=0).tolist(),
                max_gain=net.max(axis=0,initial=0).tolist())


def summarize(slots,outcomes,lengths):
    assert outcomes.shape==lengths.shape==(len(slots),4) and outcomes.dtype.kind in 'iu'
    assert np.isin(outcomes,[0,1,2,3]).all() and lengths.dtype.kind in 'iu'
    assert ((lengths>=1)&(lengths<=375)).all()
    assert (lengths[outcomes==1]<=5).all() and (lengths[outcomes==2]>5).all()
    assert (lengths[outcomes==3]==375).all()
    a,b=outcomes[:,::2],outcomes[:,1::2]
    won=(a!=0)&(b==0)
    lost=(a==0)&(b!=0)
    delta=won.astype(int)-lost
    causes=[]
    changes=[]
    for mask in [((outcomes==1)&(lengths==1)),((outcomes==1)&(lengths>1)),outcomes==2,outcomes==3]:
        changes.append(mask[:,1::2].sum(0)-mask[:,::2].sum(0))
        causes.append((won&mask[:,::2]).sum(0)-(lost&mask[:,1::2]).sum(0))
    np.testing.assert_array_equal(np.sum(causes,axis=0),delta.sum(0))
    np.testing.assert_array_equal(-np.sum(changes,axis=0),delta.sum(0))
    return dict(trials=len(slots),change_in_failures=np.array(changes).T.tolist(),
                wins=won.sum(0).tolist(),losses=lost.sum(0).tolist(),
                net=delta.sum(0).tolist(),net_by_cause=np.array(causes).T.tolist(),
                slots=per_slot(slots,delta))


def table(slot,cell,y,t):
    assert slot.shape==cell.shape and cell.dtype.kind in 'iu'
    assert ((cell>=0)&(cell<CELLS)).all() and len(slot)>0
    _,ix,inv=np.unique(slot,return_index=True,return_inverse=True)
    np.testing.assert_array_equal(cell[ix[inv]],cell)
    def row(mask):
        return summarize(slot[mask],y[mask],t[mask])
    result=dict(all=row(slice(None)),tasks=[row(cell%5==i) for i in range(5)],
                cells=[row(cell==i) for i in range(CELLS)])
    for group in ('tasks','cells'):
        for key in ('trials','wins','losses','net','net_by_cause','change_in_failures'):
            np.testing.assert_array_equal(np.sum([v[key] for v in result[group]],axis=0),result['all'][key])
        for key in ('observed','signs'):
            np.testing.assert_array_equal(np.sum([v['slots'][key] for v in result[group]],axis=0),
                                          result['all']['slots'][key])
    return result

def run(root,source):
    report=json.loads(source.read_text())
    plan=report['plan']
    assert report['tasks']==list(TASKS)
    path=root/'search45'/f"wave{plan['wave']}"
    assert digest(path/'choice.json')==report['lock']
    assert json.loads((path/'choice.json').read_text())==plan
    records=report['evaluations']
    assert len(records)==4 and [q['seed'] for q in records]==plan['evaluation_seeds']
    labels=('c1','m1','c2','m2')
    blocks=[]
    for i,r in enumerate(records):
        folder=path/str(r['seed'])
        bank=load(folder/'bank.pt')
        assert bank['info']['tags']==list(TAGS) and bank['info']['tasks']==list(TASKS)
        cells=bank['cells'].long()
        assert cells.shape==(8192,)
        slots=batch([expected(cells,r['seed']+j) for j in range(8)])
        cell=cells.numpy()[slots]
        np.testing.assert_array_equal(cell%5,np.repeat(np.arange(5)[:,None],4096,axis=1))
        rows=[read(folder,k,r,k) for k in labels]
        for (y,t,key),k in zip(rows,labels,strict=True):
            assert np.array_equal(slots,key)
            assert r['models'][k]['sha']==report['training'][k]['model']['sha']
        flags,times=[np.stack(part,axis=-1).reshape(-1,4) for part in list(zip(*rows,strict=True))[:2]]
        blocks.append((i*8192+slots.ravel(),cell.ravel(),flags,times))
    data=table(*(np.concatenate(parts) for parts in zip(*blocks,strict=True)))
    data['net_by_bank_task']=[]
    for (slots,cell,y,t),expected_rows in zip(blocks,report['result']['switches'],strict=True):
        tasks=[summarize(slots[cell%5==j],y[cell%5==j],t[cell%5==j])['net'] for j in range(5)]
        np.testing.assert_array_equal(np.sum(tasks,axis=0),[v['net'] for v in expected_rows])
        data['net_by_bank_task'].append(tasks)
    assert data['all']['net']==report['result']['net_success']
    for j,v in enumerate(data['tasks']):
        assert v['trials']==16384 and v['slots']['observed']==sum(r['slots'][j] for r in records)
        np.testing.assert_array_equal(v['net'],np.sum(data['net_by_bank_task'],axis=0)[j])
        np.testing.assert_allclose(np.array(v['net'])*100/16384,
          [report['result']['contrasts'][k][TASKS[j]]['pp'] for k in ('pair1','pair2')])
    # Check both definitions of cause. Margins include a switch to another
    # failure mode. Net conversions require a clean completion on one side.
    sibling=source.with_name(source.stem+'Outcomes.json')
    other=json.loads(sibling.read_text())
    assert other['source']==digest(source) and other['trials']==data['all']['trials']
    for j in (0,1):
        pair=other['pairs'][f'm{j+1}_minus_c{j+1}']
        for item,target in [(data['all'],pair['all']),
                            *((v,pair['tasks'][name]) for v,name in zip(data['tasks'],TASKS,strict=True))]:
            mat=np.asarray(target['matrix'])
            assert mat.shape==(4,4) and int(mat.sum())==item['trials']
            assert int(mat[1:,0].sum())==item['wins'][j] and int(mat[0,1:].sum())==item['losses'][j]
            for field,expected_row in [('net_by_cause',mat[1:,0]-mat[0,1:]),
                                       ('change_in_failures',mat.sum(0)[1:]-mat.sum(1)[1:])]:
                first,early,later,late=item[field][j]
                np.testing.assert_array_equal([first+early,later,late],expected_row)
    return dict(source=digest(source),transitions=digest(sibling),task_names=list(TASKS),
                tags=list(TAGS),order='tag * 5 + task',
                cause_order=['first_action_safety','safety_2_to_5','later_safety','timeout'],
                signs=['loss','tie','gain'],pairs=plan['first_seeds'],**data)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
