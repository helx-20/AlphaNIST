"""Check that failed, changed, relabeled and leaked score reports block unfreezing."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from warm_fit import BASE,save,digest,write_json,gate
from warm_policy import approved


def test():
    def row(n):
        return dict(n=n,mse=.01,bias=0.,prior_mse=.02,zero_mse=.03)
    def bank(rank):
        return dict(stream=dict(rank=rank,k=81920,source=BASE,signature=str(rank),
                                solver=0,actor_frozen=True,horizon=350,cap=0.))
    report=dict(all_steps=row(100000),ages={'0':row(81920),'256':row(400),'320':row(150)},prior=.02)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        path=folder/'plain.pt'
        save(path,dict(source=BASE,variant='plain',half=1,critic={'example':1}))
        candidate=dict(best=1,trace=[.01]*6,gate=gate(report),report=report,artifact=digest(path))
        development=dict(source=BASE,train=[bank(66),bank(67)],development=[bank(966)],
                         candidates=dict(plain=candidate,clock=deepcopy(candidate)),selected='plain',prior=.02)
        d=folder/'development.json'
        write_json(d,development)
        check=dict(source=BASE,development=digest(d),selected='plain',sample=bank(967),
                   artifact=digest(path),report=report,gate=gate(report))
        c=folder/'check.json'
        write_json(c,check)
        assert approved(folder,digest(c))==(check,{'example':1})
        def reject(h):
            try:
                approved(folder,h)
            except AssertionError:
                return
            raise AssertionError('unqualified release accepted')
        reject('0'*64)
        for key in ('age','margin','leak','clock','solver','weights','seed'):
            r=deepcopy(check)
            if key=='age': r['report']['ages']['320']['bias']=-.25
            if key=='margin': r['report']['all_steps']['mse']=.04
            if key=='leak': r['sample']['stream']['signature']='66'
            if key=='clock': r['selected']='clock'
            if key=='solver': r['sample']['stream']['solver']=1
            if key=='weights': r['artifact']='abc'
            if key=='seed': r['sample']['stream']['rank']=966
            c.write_text(json.dumps(r))
            reject(digest(c))
        c.write_text(json.dumps(check))
        path.write_bytes(b'changed')
        reject(digest(c))
    print('WARM_RELEASE_OK')


if __name__=='__main__':
    test()
