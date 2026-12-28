"""Construct aligned temporary counts to exercise both score reports and rejection paths."""
from pathlib import Path
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import tempfile
import numpy as np
import clock_note as cn


def run(root,cool):
    def save(name,obj):
        b=json.dumps(obj).encode('utf8')
        (root/name).write_bytes(b)
        return hashlib.sha256(b).hexdigest()
    def sample(fails):
        a=[int(fails//5)]*5
        a[0]+=int(fails%5)
        return dict(success=cn.N-fails,by_task=[cn.N//5-v for v in a],
                    safety=[v-1 for v in a],timeout=[1]*5)
    tags=cn.CODES
    q=dict(family=9 if cool else 45,inputs={},seed=cn.SEED,slots=37530)
    n0=607 if cool else 1022
    aa=(88,) if cool else cn.AGED
    results={}
    failure=lambda m,a:n0 if m=='start' else n0+10*tags.index(m)+(a-88)*2
    if cool:
        keys={m:('g78r3' if m=='start' else 'u97'+cn.KEY[m]+'88') for m in tags}
        v={k:sample(failure(m,88)) for m,k in keys.items()}
        q.update(keys=keys,successes={m:v[k]['success'] for m,k in keys.items()},tests=cn.N,
                 draws=5000,stage='clock',source='mock.json')
        q['sha']=save('mock.json',dict(trials=cn.N,slots=37530,scale=.6,order=list(v),totals=v))
    else:
        q.update(groups=[[m,a] for m in tags for a in aa],trials=cn.N)
        for a in aa:
            methods=['start','P','M','D','PR','MR','DR','F','A']
            keys={m:('s84plain84' if m=='start' else 'w88'+cn.KEY.get(m,m)+str(a)) for m in methods}
            v={k:sample(failure(m,a) if m in tags else n0) for m,k in keys.items()}
            for m in tags:
                results[m,a]=cn.values(v[keys[m]])
            prev=dict(order=list(v)[:7],totals={k:v[k] for k in list(v)[:7]})
            sha=save(f'returnPoint{a}.json',prev)
            file=f'clockPoint{a}.json'
            q['inputs'][file]=save(file,dict(at=a*1000,order=list(v),totals=v,trials=cn.N,slots=37530,controls=sha))
        q['counts']=np.stack([results[m,a] for m,a in q['groups']],-1).tolist()
    out=q['items']={}
    for x,y in cn.PAIRS:
        z=x+'_'+y
        for a in aa:
            delta=(failure(y,a)-failure(x,a))*100/cn.N
            out[z if cool else f'{z}_{a}']=dict(pp=delta,joint=[-.12,.12])
        if not cool:
            avg=float(np.mean([out[f'{z}_{a}']['pp'] for a in aa]))
            out[z+'_mean']=dict(pp=avg,joint=[-.12,.12])
    file='clockScaled97.json' if cool else 'clockFull88.json'
    save(file,q)
    with redirect_stdout(StringIO()) as buf:
        cn.report(root,cool)
    assert 'F−DR' in buf.getvalue() and 'A−F' in buf.getvalue()
    for key in out:
        out[key]['pp']+=1
        save(file,q)
        try:
            with redirect_stdout(StringIO()):
                cn.report(root,cool)
        except AssertionError:
            pass
        else:
            raise AssertionError(key)
        out[key]['pp']-=1


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        for flag in (False,True):
            run(Path(d),flag)
    print('CLOCK_NOTES_OK')
