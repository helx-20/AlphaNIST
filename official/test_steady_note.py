"""Exercise the renderer with an in-memory relabelling of two previously published tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from steady_note import render,record
from steady_report import digest,refs,route,prior,key


def relabel(p,root,k,a):
    # Only a schema test. No measured score here belongs to a post-72,000 policy.
    m='plain'
    group,names,rules=route(k,m,a)
    data=(p/f'reach73plain{a-k+68}.json').read_text()
    for old,new in [('r73plain69',key(k,m,k+1)),('r73plain70',key(k,m,k+2)),
                    ('moreplain68',prior(k,m))]:
        data=data.replace(old,new)
    d=json.loads(data)
    if a==k+1:
        d['training'][prior(k,m)]['age']=k*1000
        (root/refs(k,m,a,names)[prior(k,m)]).write_text(json.dumps(d))
    d.update(order=names,start=k,at=a*1000,inputs={x:digest(root/x) for x in refs(k,m,a,names).values()})
    for row in [d,*d['records']]:
        for field in ('counts','training','totals','models','logs'):
            if field in row:
                row[field]={x:row[field][x] for x in names}
    for b in range(k,a+1):
        d['training'][prior(k,m) if b==k else key(k,m,b)]['age']=b*1000
    for metric,row in d['pairs'].items():
        d['pairs'][metric]={x:row[x] for x in rules}
    (root/record(k,m,a)).write_text(json.dumps(d))
    return d


def test():
    p=Path(__file__).resolve().parent
    for k in (72,76):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for a in (k+1,k+2):
                d=relabel(p,root,k,a)
                note=render(root,k,'plain',a)
                assert note.count(' | 0.006 | ')==a-k+1 and '关熵' not in note
                assert ('最新减上千轮' in note)==(a==k+2)
            latest=key(k,'plain',a)
            parts=d['pairs']['clean']['plain_start']['by_task']
            for obj,field,v in ((d['training'][latest],'entropy_off',1),(d['training'][prior(k,'plain')],'lr',0),
                                (parts,slice(None),[parts[0]+1,parts[1]-1,*parts[2:]])):
                old=obj[field]
                obj[field]=v
                (root/record(k,'plain',a)).write_text(json.dumps(d))
                try:
                    render(root,k,'plain',a)
                except AssertionError:
                    pass
                else:
                    raise AssertionError('inconsistent metrics or inputs accepted')
                obj[field]=old
    print('Open-only timeline, references, parent receipts and task counts checked')


if __name__=='__main__':
    test()
