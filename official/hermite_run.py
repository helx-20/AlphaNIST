"""Read-only actor diagnostics. Run phases in order; sharding is by entire dual-card batch."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from hermite_runtime import PILOT,FIRST,SECOND,THIRD,folder_for,records,manifest,inputs,frozen,chunk
from hermite_runtime import CODE,POLICY,MODEL,CENTER,FITTED
from hermite_io import load,save,partition,source,source_key,keys,training,sealed,touch,report_fit
from hermite_path import replay,LABELS
from hermite_fit import fit,predict,EPOCHS
from hermite_stats import calibration,row
from state_risk import digest


def receipt(jobs,root,work,out,pilot,decision):
    x=manifest(jobs,root,work,decision,PILOT if pilot else None)
    if pilot:
        sig,r=records(work,'pilot')
        assert [source_key(q) for q in x['records']]==[source_key(q) for q in r.values()]
        x.update(reference=sig)
    print('INPUTS',save(out/'inputs.json',x),len(x['records']),flush=True)


def cohort(pilot,name,shard,num):
    assert 0<=shard<num<=8
    if name=='test':
        seq=list(range(PILOT,PILOT+4)) if pilot else list(range(SECOND,THIRD+96))
    elif name=='prepare':
        seq=sorted({i for kind in ('train','select') for i,j in keys(pilot,kind)})
    else:
        assert name=='calibrate' and (shard,num)==(0,1)
        seq=sorted({i for i,j in keys(pilot,'calibrate')})
    return seq[shard::num]


def reduce_paths(frozen_model,folder,rec,kind,head=None,law=None,*,prepare=False):
    actor,net,centers,scale=frozen_model
    twin=kind=='pairs'
    tape,w,expected,dt,use=chunk(folder,rec,kind,law)
    result=replay(actor,net,tape,w,expected,centers,scale,twin=twin,head=head,fit=prepare)
    stats,meta=result[:2]
    assert meta['rows']==rec['rows'][kind]['rows'] and meta['paths']==rec['rows'][kind]['paths']
    meta.update(index=rec['index'],rank=rec['rank'],sha=rec['rows'][kind]['sha'])
    # Retain the independently collected, already checked V in comparisons, avoiding drift in the baseline.
    stats[:,:,0]=expected
    if prepare:
        return result[2],meta
    return stats.numpy(),meta,dt.numpy(),None if use is None else use.numpy()


def prepare(jobs,work,out,pilot,shard,num,dev):
    sig,train=source(out,pilot)
    folder,_=folder_for(jobs,PILOT if pilot else FIRST)
    model=frozen(jobs,work,dev)
    for i in cohort(pilot,'prepare',shard,num):
        since=time.monotonic()
        for j in (0,1):
            file=out/f'label-{i}-{j}.pt'
            r=train[i,j]
            if file.exists():
                datum=load(file)
                assert datum['inputs']==sig and datum['meta']['sha']==r['rows']['reference']['sha']
                assert (datum['meta']['index'],datum['meta']['rank'])==(i,j)
                del datum
                continue
            x,m=reduce_paths(model,folder,r,'reference',prepare=True)
            m['role']=partition(i,pilot)
            body=dict(inputs=sig,meta=m,rows=x,sigma=model[0].distribution.std_param.detach().cpu())
            save(file,body)
            del x,body
        print('PREPARED',i,round(time.monotonic()-since,2),torch.cuda.max_memory_allocated()//2**20,flush=True)


def combine(out,pilot,sig,train,tag,dev):
    order=keys(pilot,tag)
    n=sum(train[k]['rows']['reference']['rows'] for k in order)
    buf=torch.empty(n,LABELS,dtype=torch.float32,device=dev)
    offset=0
    files=[]
    sigma=None
    for i,j in order:
        r=train[i,j]
        file=out/f'label-{i}-{j}.pt'
        data=load(file)
        x=data['rows']
        m=data['meta']
        assert data['inputs']==sig and (m['index'],m['rank'],m['role'])==(i,j,tag)
        assert m['sha']==r['rows']['reference']['sha'] and m['rows']==r['rows']['reference']['rows']
        assert x.shape==(m['rows'],LABELS) and x.dtype==torch.float32 and torch.isfinite(x).all()
        if sigma is not None:
            assert torch.equal(sigma,data['sigma'])
        sigma=data['sigma']
        buf[offset:offset+len(x)]=x
        offset+=len(x)
        files.append(dict(m,label=digest(file)))
    assert offset==n and sigma is not None and len(files)==len(order)
    return buf,files,sigma


def train_model(out,pilot,dev):
    sig,train=source(out,pilot)
    x,a,sigma=combine(out,pilot,sig,train,'train',dev)
    y,b,q=combine(out,pilot,sig,train,'select',dev)
    assert torch.equal(sigma,q)
    found=fit(x,y,sigma.to(dev),sum(r['energy'] for r in a),epochs=1 if pilot else EPOCHS,verbose=not pilot)
    pin=save(out/'net.pt',dict(inputs=sig,pilot=pilot,policy=POLICY,files=a+b,fit=found))
    assert training(out,pilot,sig)[0]==pin
    print('SELECTED',pin,found['selected']['width'],found['selected']['epoch'],flush=True)


def calibrate(jobs,work,out,pilot,dev):
    sig,train=source(out,pilot)
    weight,net=training(out,pilot,sig)
    folder,_=folder_for(jobs,PILOT if pilot else FIRST)
    model=frozen(jobs,work,dev)
    assert torch.equal(net['fit']['prep']['sigma'],model[0].distribution.std_param.detach().cpu())
    head=predict(net['fit'],dev)
    data=[]
    for i,j in keys(pilot,'calibrate'):
        stats,meta,_,_=reduce_paths(model,folder,train[i,j],'reference',head)
        data.append(dict(meta,sum=stats.sum(0).tolist()))
        if j:
            print('CALIBRATED',i,flush=True)
    alpha=calibration(np.asarray([a['sum'] for a in data]))
    result=dict(pilot=pilot,version=CODE,policy=POLICY,center=CENTER,risk_head=FITTED,fork_head=MODEL,
                inputs=sig,weights=weight,training=report_fit(net['fit']),preparation=net['files'],
                alpha=alpha,calibration=data)
    h=save(out/'lock.json',result)
    assert sealed(out,pilot,sig)[0]==h
    print('LOCKED',h,flush=True)


def test(jobs,root,work,out,pilot,shard,num,dev):
    binding,full=records(work,'pilot' if pilot else 'formal')
    sig,train=source(out,pilot,full)
    lock,report,net=sealed(out,pilot,sig)
    model=frozen(jobs,work,dev)
    assert torch.equal(net['prep']['sigma'],model[0].distribution.std_param.detach().cpu())
    head=predict(net,dev)
    _,_,law,_=inputs(root,work)
    dirs={i:folder_for(jobs,i)[0] for i in ([PILOT] if pilot else [SECOND,THIRD])}
    for i in cohort(pilot,'test',shard,num):
        file=out/f'check-{i}.json'
        if file.exists():
            d=load(file)
            assert d['index']==i and d['lock']==lock and d['reference']==binding
            continue
        since=time.monotonic()
        folder=dirs[PILOT if pilot else SECOND if i<THIRD else THIRD]
        cards=[]
        for j in (0,1):
            rec=full[i,j]
            if not pilot:
                assert (i,j) not in train and partition(i,pilot)=='test'
            v,m,steps,_=reduce_paths(model,folder,rec,'reference',head,law)
            g,p,d,u=reduce_paths(model,folder,rec,'pairs',head,law)
            x=row(v,steps,g,d,u,rec['new'])
            cards.append(dict(base=m,forks=p,measurement=x.tolist()))
        save(file,dict(index=i,reference=binding,lock=lock,cards=cards))
        print('HELD',i,round(time.monotonic()-since,2),torch.cuda.max_memory_allocated()//2**20,flush=True)


def main(jobs,root,work,out,mode,operation,shard,num,decision):
    assert mode in ('pilot','formal')
    pilot=mode=='pilot'
    assert out.is_dir() and out.name.startswith('hermite95'+mode)
    touch(out)
    torch.set_num_threads(2)
    if operation=='receipt':
        return receipt(jobs,root,work,out,pilot,decision)
    if operation=='report':
        from hermite_report import summarize
        return summarize(work,out,pilot)
    assert torch.cuda.device_count()==1 and torch.is_grad_enabled()
    torch.set_float32_matmul_precision('high')
    dev='cuda:0'
    if operation=='prepare':
        prepare(jobs,work,out,pilot,shard,num,dev)
    elif operation=='fit':
        train_model(out,pilot,dev)
    elif operation=='calibrate':
        calibrate(jobs,work,out,pilot,dev)
    else:
        assert operation=='test'
        test(jobs,root,work,out,pilot,shard,num,dev)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:5]),*sys.argv[5:7],*map(int,sys.argv[7:9]),sys.argv[9])
