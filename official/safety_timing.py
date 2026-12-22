"""Time to a safety failure conditional on such a failure in the original episode.

The frozen episode classifier and its labels are unchanged. The timing model
sees only pre-action observations from episodes ending in a safety failure.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from cause_risk import FLAGS, labels
from episode_draw import sample_steps
from state_risk import Risk, digest, features, load, predict

FROZEN = '426e2dbb4927af0f1f3024757a50d9baf0def03afa06d49e68872fe370099ea2'
START = '95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
WINDOW = 8
SEED = 13704
PER_EPISODE = 63


def lead(length):
    """One for the state before the terminal action, length for the initial state."""
    assert length.ndim==1 and length.dtype==torch.long and len(length)>0
    assert ((length>=1)&(length<=375)).all()
    return length.cumsum(0).repeat_interleave(length)-torch.arange(int(length.sum()))


def combined(safety, soon):
    """An ordering score with a floor on the contribution from later failures."""
    assert safety.shape==soon.shape
    return safety*(.125+.875*soon)


def conditional_ce(logits, length):
    target = (lead(length)<=WINDOW).long()
    assert logits.shape==(len(target),2)
    loss = F.cross_entropy(logits,target,reduction='none')
    return (loss.double()/length.repeat_interleave(length)).sum()/len(length)


def subset(folder, record, bank):
    meta = json.loads((folder/'index.json').read_text())
    assert folder.name==record['folder'] and meta['horizon_steps']==375
    assert digest(folder/'bank.pt')==meta['bank']==bank
    assert [r['seed'] for r in meta['trials']]==record['seeds']
    assert len(meta['trials'])*2560==record['episodes'] and not record['excluded']
    states, times = [], []
    for row in meta['trials']:
        assert row['flags']==FLAGS and row['sha']==START and row['factor']==.9 and not row['excluded']
        length = torch.tensor(row['length'])
        result = labels(torch.tensor(row['outcome'],dtype=torch.bool),length)
        data = load(folder/('batch-'+str(row['seed'])+'.pt'))
        assert data['row']==row and data['bank']==bank and data['max_error']<=1.e-5
        assert torch.equal(data['offsets'].diff(),length) and data['offsets'][0]==0
        assert torch.equal(data['failed'],result!=0) and len(length)==2560
        assert torch.equal(data['step_failed'],(result!=0).repeat_interleave(length))
        unsafe = result==1
        ids = unsafe.repeat_interleave(length)
        if not ids.any():
            continue
        x = features(data['policy'][ids],data['tables'],data['mesh'][ids],data['poses'][ids])
        assert torch.isfinite(x).all() and x.shape==(int(length[unsafe].sum()),294)
        states.append(x)
        times.append(length[unsafe])
    return torch.cat(states),torch.cat(times)


def data(root, ref, indices, split):
    states, lengths, sources = [], [], []
    for j in indices:
        row, bank = ref['records'][j],ref['banks'][j]
        folder = root/row['folder']
        x, length = subset(folder,row,bank)
        sources.append(dict(folder=folder.name,bank=bank,index=digest(folder/'index.json'),
                            episodes=len(length),steps=len(x)))
        print('TIMING_INPUT',folder.name,len(length),len(x),flush=True)
        states.append(x)
        lengths.append(length)
    x, length = torch.cat(states),torch.cat(lengths)
    assert len(length)==ref['labels'][split]['episodes'][1]
    assert len(x)==ref['labels'][split]['steps'][1]==int(length.sum())
    return x,length,dict(sources=sources,episodes=len(length),steps=len(x),
                        within=int((lead(length)<=WINDOW).sum()),
                        first_only=int((length==1).sum()))


def estimate(train, dev, mu, sd, *, epochs=16):
    torch.manual_seed(SEED)
    net = Risk(2)
    net.mu.copy_(mu)
    net.sd.copy_(sd)
    assert torch.all(net.sd>0)
    x, lengths = train
    y = (lead(lengths)<=WINDOW).long()
    assert len(x)==len(y)
    opt = torch.optim.Adam(net.parameters(),lr=5.e-4)
    history, best = [], float('inf')
    for epoch in range(1,epochs+1):
        net.train()
        rng = torch.Generator().manual_seed(SEED+epoch)
        picked = sample_steps(lengths,PER_EPISODE,rng)
        assert len(picked)==PER_EPISODE*len(lengths)
        for ids in picked[torch.randperm(len(picked))].split(2048):
            loss = F.cross_entropy(net(x[ids]),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        err = float(conditional_ce(predict(net,dev[0]),dev[1]))
        assert 0<=err<float('inf')
        history.append(dict(epoch=epoch,ce=err,within=int(y[picked].sum()),
                            draw=hashlib.sha256(picked.numpy().tobytes()).hexdigest()))
        print('TIMING_VALID',epoch,err,flush=True)
        if err<best:
            best, chosen, state = err,epoch,copy.deepcopy(net.state_dict())
        if epoch-chosen>=4:
            break
    net.load_state_dict(state)
    return net.eval(), chosen, history


def network(path, device='cpu'):
    blob = load(path)
    r = blob['summary']
    assert r['start']==START and r['previous']==FROZEN and r['seed']==SEED
    assert r['lead']==WINDOW and r['per_episode']==PER_EPISODE
    assert r['train']['episodes']==8650 and r['train']['steps']==440544
    assert r['valid']['episodes']==200 and r['valid']['steps']==10075
    assert r['chosen']==min(r['curve'],key=lambda a:a['ce'])['epoch']
    model = Risk(2)
    model.load_state_dict(blob['model'])
    return model.eval().to(device)


def run(root,dest):
    assert not dest.with_suffix('.pt').exists() and not dest.with_suffix('.json').exists()
    frozen = root/'StableEqual20.pt'
    assert digest(frozen)==FROZEN
    blob = load(frozen)
    ref = blob['summary']
    assert ref['sha']==START and ref['sampling']['k']==PER_EPISODE
    assert len(ref['records'])==len(ref['banks'])==len(set(ref['banks']))==22
    from capture import check_disjoint
    prior = []
    for row, stamp in zip(ref['records'],ref['banks'],strict=True):
        src = root/row['folder']/'bank.pt'
        assert digest(src)==stamp
        cur = load(src)
        for bank in prior:
            check_disjoint(cur,bank)
        prior.append(cur)
    raw = blob['model']
    x,l,t = data(root,ref,[0,*range(3,22)],'train')
    v,n,d = data(root,ref,[1],'valid')
    assert {z['bank'] for z in t['sources']}.isdisjoint(z['bank'] for z in d['sources'])
    net, chosen, history = estimate((x,l),(v,n),raw['mu'],raw['sd'])
    summary = dict(start=START,previous=FROZEN,seed=SEED,lead=WINDOW,per_episode=PER_EPISODE,
                   train=t,valid=d,chosen=chosen,curve=history,normalization='frozen',
                   target='remaining actions including the current one <= 8 given eventual safety failure')
    with dest.with_suffix('.pt').open('xb') as f:
        torch.save(dict(model=net.state_dict(),summary=summary),f)
    check = network(dest.with_suffix('.pt'))
    torch.testing.assert_close(predict(net,v),predict(check,v),rtol=0.,atol=0.)
    summary['sha'] = digest(dest.with_suffix('.pt'))
    with dest.with_suffix('.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print('TIMING_OK',summary['sha'],chosen,flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    run(Path(sys.argv[1]),Path(sys.argv[2]))
