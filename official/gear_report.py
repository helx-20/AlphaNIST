"""Report one mixed-bank large gear evaluation, excluding solver failures."""
import json
import sys
from pathlib import Path


def summarize(data):
    assert data['info']['tasks']==['gear_mesh_large'] and len(data['info']['tags'])==7
    rows = data['trials']
    assert len({(r['sha'],r['factor']) for r in rows})==1
    assert len({r['seed'] for r in rows})==len(rows)
    totals = dict(valid=0,excluded=0,success=0,abnormal=0,contact=0,oob=0,timeout=0)
    for r in rows:
        assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        assert len(set(r['lane']))==len(r['lane'])
        assert len(r['lane'])+r['excluded']==32768//len(rows)
        totals['excluded']+=r['excluded']
        for task,tag,length,y in zip(r['task'],r['tag'],r['length'],r['outcome'],strict=True):
            assert r['names'][task]=='gear_mesh_large' and 0<=tag<7 and 1<=length<=350
            assert len(y)==5 and any(y)
            totals['valid']+=1
            totals['success']+=int(y[3] and not any(y[:3]))
            for k,i in [('abnormal',0),('contact',1),('oob',2),('timeout',4)]:
                totals[k]+=y[i]
        assert len(r['task'])==len(r['lane'])
    assert totals['valid']+totals['excluded']==32768
    totals['rate']=totals['success']/totals['valid']
    return totals


if __name__=='__main__':
    print(summarize(json.loads(Path(sys.argv[1]).read_text())))
