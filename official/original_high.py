"""Read-only assertions on the unmodified simulation backend and the complete task-uniform catalog."""
import json
from pathlib import Path
import sys
import torch
from clean_high import PARENTS, source, sealed, digest, write

GROUPS={"gdn":["gdu","gdu","rows",[0,1,6,7],"0a41d99423ef727787f742e8593e861abc10369cf0c4ad76f4111576fb06afaf","0df2e09e1e7fc43b5a3e6d5e732bc934fce54e7f69d59fc25bf1521ce89bd9f8"],"bn":["bx","bxr","base",[0,1],"9c7d0ea73b5f274081fd42bf9e88c879850494ba1a308e5e43fcf47485dc8221","a0dd589bdb1159e3a2f8d8573dfc2a1d7a8e9a15dc30c4042720acc8801b13f5"],"gsn":["gsx","gsxrk","rows",[2,3],"b5efd4491cd44087161427070ba25692c6a0442c14c920a9699d0588647b0984","e595900eda425b8498102d59025c7f09065a7ed2f2e5072666275a2679da4251"],"gdp":["gdu","gdu","rows",[4,5,6,7],"0a41d99423ef727787f742e8593e861abc10369cf0c4ad76f4111576fb06afaf","0df2e09e1e7fc43b5a3e6d5e732bc934fce54e7f69d59fc25bf1521ce89bd9f8"]}
FULL='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
ORIGINAL='5631e4c768ef9ca20162933978262811ffc7b31b58b74c69f9f8807d65ee48c5'
ENGINE='''"""Only read fields. Do not modify simulation parameters, sensors, buffers or solver."""
from stable_engine import configure,backend


def setup(cfg):
    # Mode n only verifies default settings.
    configure(cfg,'n')


def valid(raw,initial=False):
    if not initial:
        return
    proof=backend(raw,'n')
    core=raw.sim.backend_manager.backend
    d=core.solver.mjw_data
    assert not proof['solver'] and not proof['sort'] and not proof['skip']
    assert d.nworld==4096 and d.njmax==1024 and d.naconmax==256*d.nworld
    print('NATIVE_STATUS',d.nworld,d.njmax,d.naconmax,0,0,0,flush=True)
'''

FULL_IMPL="""


def full_catalog():
    import hashlib
    assert 'MASK_DIR' not in os.environ
    zero=bytes(262144)
    assert hashlib.sha256(zero).hexdigest()==CERT
    return torch.zeros(262144,dtype=torch.bool)
"""


def build(w,name):
    old,qa,method,gpus,code,reader=GROUPS[name]
    b=sealed(w/('clean130'+old),'version.sha',code)
    t=sealed(w/('preflight155'+qa),'files.sha',reader)
    def swap(table,file,x,y,n=1):
        assert table[file].count(x)==n,(file,x,table[file].count(x))
        table[file]=table[file].replace(x,y)
    c='core/'
    if name=='gdp':
        other=sealed(w/'clean130gdb','version.sha','945ffbe1a2f774af8d4ee155b7adc46c5d916c39eb9b28b5ba3f97c0c42edec2')
        rev=sealed(w/'preflight155mr4kr','files.sha','4a44908d0c8737e30a025829978519d7ec96f77b4f60f3f8ee52cbd49a193b3c')
        for f in ['global_quota.py','global_draw.py']:
            b[c+f]=other[c+f]
        t['global_reconcile.py']=rev['global_reconcile.py']
    assert b['parent.json'].strip() and json.loads(b['parent.json'])['sha']==PARENTS[1]['sha']
    train=b[c+'train.py'].replace("    from clean_engine import valid\n    valid(self.env.unwrapped,True)\n","").replace(
        "        from clean_engine import setup\n        setup(kwargs['cfg'])\n","")
    assert digest(train.encode())==ORIGINAL
    b[c+'clean_engine.py']=b['clean_engine.py']=ENGINE
    swap(b,c+'clean_ancestor.py',f"['CLEAN_VERSION']=='{old}'",f"['CLEAN_VERSION']=='{name}'")
    swap(b,c+'search_trial.py','(8,2000)','(8,7000)')
    swap(b,c+'pool_schedule.py','2000,4000)','2000,4000,7000)')
    f=c+'clean_law.py'
    swap(b,f,'Masked task-uniform target','Full task-uniform target')
    swap(b,f,"from initial_mask import read", "")
    swap(b,f,"'63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'",repr(FULL))
    swap(b,f,"    bad,row=read(Path(os.environ['MASK_DIR']),0,CERT)\n    assert row['drop']==17 and len(cells)==262144",
         "    bad=full_catalog()\n    assert len(cells)==262144 and method() in ('base','rows')")
    swap(b,f,'int((d.q==0).sum())==17','int((d.q==0).sum())==0\n    assert torch.equal(d.p,d.q) and (d.ratio==1).all()')
    b[f]+=FULL_IMPL
    b['clean_law.py']=b[f]
    a,s='clean_review.py','clean_snapshot.py'
    swap(t,a,'from initial_mask import read','from clean_law import full_catalog')
    swap(t,s,'events, read, sha','events, full_catalog, sha')
    for f,k in [(a,'bad'),(s,'mask')]:
        swap(t,f,'(8,2000)','(8,7000)')
        swap(t,f,"=='"+old+"'","=='"+name+"'")
        swap(t,f,f"    {k},row=read(shared/'training/screen130/v1',0,CERT)\n    assert row['drop']=={k}.sum()==17",
             f"    {k}=full_catalog()\n    assert not {k}.any() and CERT=='{FULL}'")
    oldline,=[z for z in t[a].splitlines() if "assert host[0]==tag" in z]
    swap(t,a,oldline,"    assert host==[tag,*"+repr(list(map(str,gpus)))+",LAB,version]")
    oldline,=[z for z in t[a].splitlines() if "'CLEAN_BOUNDS'" in z]
    swap(t,a,oldline,
        "    assert fields(log,'NATIVE_STATUS')==[['4096','1024','1048576','0','0','0']]*"+str(len(gpus))+"\n"
        "    assert not fields(log,'CLEAN_BOUNDS') and len(fields(log,'SOLVE_ENGINE'))=="+str(len(gpus))+"\n"
        "    assert all(x[0]=='n' for x in fields(log,'SOLVE_ENGINE'))")
    swap(t,a,'    p,q,cdf=law(cells,score,bad,m)',
         "    p,q,cdf=law(cells,score,bad,m)\n    assert (p>0).all() and torch.equal(p,q) and len(p)==262144")
    for table in [b,t]:
        for file,txt in table.items():
            if file.endswith('.py'):
                compile(txt,file,'exec')
    return b,t


def main(w,root,run):
    torch.set_num_threads(1)
    parent=source(root,PARENTS[1])
    assert (parent['iteration'],parent['adam'])==(113000,2260020)
    all_groups={k:build(w,k) for k in GROUPS}
    for k,(b,t) in all_groups.items():
        assert parent==json.loads(b['parent.json'])
        if run:
            a=write(w/('clean130'+k),b,'version.sha')
            r=write(w/('preflight155'+k),t,'files.sha')
            print('NATIVE',k,a,r)
        else:
            print('PLAN',k,len(b),len(t))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('check','build')
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='build')
