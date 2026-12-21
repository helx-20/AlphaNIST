"""Three-way outcome prediction on exactly the original binary classifier data."""
import json
from pathlib import Path
import sys
import torch
from expand_risk import collect
from state_risk import Risk,load,digest,fit,read,predict,measures,task_metrics

NAMES=['success','safety','timeout']
FLAGS=['abnormal','assembly_contact_force','oob','success','time_out']


def labels(flags,length):
    assert flags.dtype==torch.bool and flags.shape==(len(length),5)
    assert ((length>0)&(length<=375)).all()
    safety=flags[:,:3].any(1)
    success=flags[:,3]&~safety
    timeout=~safety&~success
    assert (flags[timeout,4]&(length[timeout]==375)).all()
    return safety.long()+2*timeout.long()


def relabel(folders,original):
    offset=0
    episodes=torch.zeros(3,dtype=torch.long)
    steps=torch.zeros_like(episodes)
    for folder in folders:
        meta=json.loads((folder/'index.json').read_text())
        assert meta['horizon_steps']==375
        for row in meta['trials']:
            assert row['flags']==FLAGS and not row['excluded'] and row['factor']==.9
            length=torch.tensor(row['length'])
            y=labels(torch.tensor(row['outcome'],dtype=torch.bool),length)
            episodes.add_(torch.bincount(y,minlength=3))
            steps.scatter_add_(0,y,length)
            expanded=y.repeat_interleave(length)
            chunk=original[offset:offset+len(expanded)]
            assert torch.equal(chunk,(expanded!=0).long())
            chunk.copy_(expanded)
            offset+=len(expanded)
    assert offset==len(original)==int(steps.sum())
    return dict(episodes=episodes.tolist(),steps=steps.tolist())


def diagnose(net,split):
    x,y,t,m,_=split
    pred=predict(net,x).softmax(1)
    result={}
    for name,label,p in [('safety',y==1,pred[:,1]),('timeout',y==2,pred[:,2]),
                         ('any',y!=0,pred[:,1]+pred[:,2])]:
        out={}
        for k,mask in [('start',t==0),('step20',t==20),('step40',t==40),('all',t>=0)]:
            out[k]=measures(label[mask].long(),p[mask])
        out['within_task']=task_metrics(label.long(),p,t,m)
        result[name]=out
    return result


def network(path,reference,device='cpu'):
    data=load(path)
    meta=data['summary']
    assert meta['classes']==NAMES and meta['score']=='safety' and meta['seed']==731
    for key in ('sha','banks','records','extra_train','counts'):
        assert meta[key]==reference[key]
    assert meta['labels']['train']['episodes']==[808444,8650,2106]
    assert meta['labels']['train']['steps']==[50530266,440544,789750]
    net=Risk(3).to(device)
    net.load_state_dict(data['model'])
    return net.eval()


def main(prefix,dest,equal=False):
    torch.set_num_threads(4)
    assert not dest.with_suffix('.pt').exists() and not dest.with_suffix('.json').exists()
    source=prefix.with_suffix('.pt')
    assert digest(source)=='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    ref=load(source)['summary']
    folders=[prefix.with_name(x['folder']) for x in ref['records']]
    train,hashes,records,counts=collect(folders,ref['sha'],prefix.parent.parent)
    assert hashes==ref['banks'] and records==ref['records'] and counts==ref['counts']
    valid=read(folders[1],ref['sha'])
    count=dict(train=relabel([folders[0],*folders[3:]],train[1]),
               valid=relabel([folders[1]],valid[1]))
    assert count['train']['episodes']==[808444,8650,2106]
    assert count['train']['steps']==[50530266,440544,789750]
    print('CAUSE_LABELS',count,flush=True)
    early={}
    sampling=None
    if equal:
        from episode_draw import EpisodeDraw
        sampling=EpisodeDraw([folders[0],*folders[3:]],train[1])
        assert sampling.meta['rows']==819200*63
    net,epoch,curve=fit(train,valid,early,outputs=3,sampling=sampling)
    del train,valid
    update=min(early,key=early.get) if epoch==1 else epoch*max(early)
    diag=read(folders[2],ref['sha'])
    count['diag']=relabel([folders[2]],diag[1])
    summary=dict(sha=ref['sha'],source=digest(source),banks=hashes,records=records,counts=counts,
                 count_fields=ref['count_fields'],extra_train=ref['extra_train'],seed=731,
                 classes=NAMES,score='safety',labels=count,epoch=epoch,best_update=update,
                 valid_ce=curve,first_epoch_ce=early,diagnostic=diagnose(net,diag))
    if sampling is not None:
        summary['sampling']=sampling.meta
    with dest.with_suffix('.pt').open('xb') as f:
        torch.save(dict(model=net.state_dict(),summary=summary),f)
    check=network(dest.with_suffix('.pt'),ref)
    torch.testing.assert_close(predict(check,diag[0][:1000]),predict(net,diag[0][:1000]))
    with dest.with_suffix('.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print('CAUSE_FITTED',dest,digest(dest.with_suffix('.pt')),update,summary['diagnostic']['safety']['all'],flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3 and not (len(sys.argv)==4 and sys.argv[3]=='--equal-episodes'):
        sys.exit('cause_risk.py BINARY_PREFIX DEST [--equal-episodes]')
    main(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)==4)
