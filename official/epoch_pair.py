"""Replay both three-class fits to their first complete pass, without model selection."""
import json
import math
from pathlib import Path
import sys
import torch
from cause_diagnostic import run as diagnostic
from cause_risk import diagnose,relabel,network
from episode_draw import EpisodeDraw
from expand_risk import collect
from state_risk import load,digest,fit,read


def replay(train,valid,diag,folders,ref,labels,path,prior,equal):
    old=load(prior)['summary']
    assert old['labels']==labels and ('sampling' in old)==equal
    assert old['seed']==731 and old['classes']==['success','safety','timeout']
    for k in ('sha','records','banks','counts','extra_train'):
        assert ref[k]==old[k]
    draw=EpisodeDraw([folders[0],*folders[3:]],train[1]) if equal else None
    rows=draw.meta['rows'] if equal else len(train[1])
    assert rows==(819200*63 if equal else 51760560)
    updates=math.ceil(rows/2048)
    print('EPOCH_START',path.name,rows,updates,flush=True)
    early={}
    net,epoch,history=fit(train,valid,early,outputs=3,sampling=draw,one_epoch=True)
    assert epoch==len(history)==1 and max(early)==updates and early[updates]==history[0]
    assert early.keys()==old['first_epoch_ce'].keys()
    error=max(abs(v-old['first_epoch_ce'][i]) for i,v in early.items())
    assert history[0]==old['valid_ce'][0] and error==0.,(history[0],old['valid_ce'][0],error)
    state=dict(old,epoch=epoch,valid_ce=history,first_epoch_ce=early,
               best_update=None,completed_update=updates,selection='end of first full epoch',
               diagnostic=diagnose(net,diag))
    audit=dict(prior_sha=digest(prior),updates=updates,rows=rows,valid_ce=history[0],
               checkpoints=len(early),max_validation_ce_delta=error)
    if equal:
        assert draw.meta==dict(old['sampling'],epoch_index_sha=old['sampling']['epoch_index_sha'][:1])
        assert draw.meta['steps_per_epoch']==[63*n for n in labels['train']['episodes']]
        state['sampling']=draw.meta
        audit['sampling']=draw.meta
    with path.open('xb') as f:
        torch.save(dict(model=net.state_dict(),summary=state),f)
    check=network(path,ref)
    assert all(torch.equal(v,check.state_dict()[k]) for k,v in net.state_dict().items())
    audit['model_sha']=digest(path)
    print('EPOCH_OK',path.name,history[0],error,flush=True)
    return audit


def run(prefix,dest):
    torch.set_num_threads(4)
    source=prefix.with_suffix('.pt')
    assert digest(source)=='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    ref=load(source)['summary']
    dest.mkdir(exist_ok=False)
    folders=[prefix.with_name(x['folder']) for x in ref['records']]
    train,hashes,records,counts=collect(folders,ref['sha'],prefix.parent.parent)
    assert hashes==ref['banks'] and records==ref['records'] and counts==ref['counts']
    valid=read(folders[1],ref['sha'])
    diag=read(folders[2],ref['sha'])
    labels=dict(train=relabel([folders[0],*folders[3:]],train[1]),
                valid=relabel([folders[1]],valid[1]),diag=relabel([folders[2]],diag[1]))
    assert labels['train']['episodes']==[808444,8650,2106]
    audit={}
    for arm,model in [('all_steps','StableCause20.pt'),('equal_steps','StableEqual20.pt')]:
        audit[arm]=replay(train,valid,diag,folders,ref,labels,dest/(arm+'.pt'),
                          prefix.with_name(model),arm=='equal_steps')
    del train,valid,diag
    out=diagnostic(prefix,dest/'equal_steps.pt',reference_cause=dest/'all_steps.pt')
    assert all(audit[k]['model_sha']==v for k,v in out['classifiers'].items())
    out['full_epoch']=audit
    with (dest/'epochPair53.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print('EPOCH_PAIR_OK',out['all_safety_auc'],flush=True)


if __name__=='__main__':
    if len(sys.argv)!=3:
        sys.exit('epoch_pair.py BINARY_PREFIX EMPTY_DESTINATION_PATH')
    run(Path(sys.argv[1]),Path(sys.argv[2]))
