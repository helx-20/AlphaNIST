"""Report an existing, failed risk refresh comparison without modifying or retrying it."""
from pathlib import Path
import hashlib
import json
import os
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mismatch(a,b,path=()):
    if type(a)==type(b)==dict:
        for k in sorted(set(a)|set(b)):
            if k not in a or k not in b:
                yield dict(path=[*path,k],absent='computed' if k not in a else 'stored')
            else:
                yield from mismatch(a[k],b[k],(*path,k))
    elif type(a)==type(b) and type(a) in (list,tuple):
        if len(a)!=len(b):
            yield dict(path=list(path),lengths=[len(a),len(b)])
        for i,(x,y) in enumerate(zip(a,b)):
            yield from mismatch(x,y,(*path,i))
    elif a!=b:
        yield dict(path=list(path),computed=repr(a)[:128],stored=repr(b)[:128])


def record(exc,verify,destination):
    """Called only from the handler. Never import or patch the fit or verification module."""
    tb=exc.__traceback__
    while tb is not None and tb.tb_frame.f_code is not verify.__code__:
        tb=tb.tb_next
    if tb is None:
        return None
    obj=tb.tb_frame.f_locals
    report=dict(verifier=digest(verify.__code__.co_filename),line=tb.tb_lineno,
                capture=digest(__file__),modules={})
    for key in ('train','rescore'):
        if key in obj and hasattr(obj[key],'__code__'):
            report['modules'][key]=digest(obj[key].__code__.co_filename)
    path=obj.get('path')
    if isinstance(path,Path) and path.is_file():
        report['file']=path.name
        report['sha']=digest(path)
    summary=obj.get('summary')
    if type(summary)==dict:
        report['step']=summary.get('at')
        report['threads']=summary.get('threads')
        current=obj.get('updated')
        if type(current)==dict and 'summary' in current:
            found=current['summary']
            target={k:v for k,v in summary.items() if k not in ('reference','scores')}
            if found.get('at')==target.get('at'):
                report['changes']=list(mismatch(found,target))
    name=Path(destination).name+f'.mismatch-{os.getpid()}-{time.time_ns()}.json'
    with open(name,'x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    return name
