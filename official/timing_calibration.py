"""Platt scaling on the original development catalog. No fitting on a diagnostic stream."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from capture import check_disjoint
from cause_risk import relabel
from drift_source import bindings
from safety_timing import START, WINDOW, FROZEN, combined, lead
from score_split import scales
from state_risk import digest, load, predict, read
from timing_diagnostic import calibration, models, profile
from timing_report import allocate, coverage, link, WARM, HORIZON
from timing_stream import build_config

EPS = 1.e-6
LOCK = '820628f41f14bc1f9025f248c0d4e4556b06252544b7841c8d7d6dc20f070a2b'


def fixed_input(path):
    from hashlib import sha256
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=LOCK:
        raise ValueError('expected the frozen calibration from the development catalog')
    return json.loads(raw)


def logit(p):
    x = np.asarray(p, dtype=np.float64)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    x = x.clip(EPS,1-EPS)
    return np.log(x)-np.log1p(-x)


def inverse(z):
    return np.exp(-np.logaddexp(0., -z))


def transform(p, curve):
    assert curve['slope']>=0 and curve['clip']==EPS
    return inverse(curve['slope']*logit(p)+curve['offset'])


def fit(p, y):
    """Fit the log odds, constraining slope >= 0. Inputs have equal frame weights."""
    assert y.ndim==1 and y.dtype==bool and y.shape==p.shape and 0<y.sum()<len(y)
    x = logit(p)
    target = y.astype(np.float64)
    offset = float(logit(target.mean()))
    theta = np.array([offset,0.])
    def nll(v):
        z = v[0]+x*v[1]
        return np.mean(np.logaddexp(0.,z)-target*z)
    gradient = float(np.mean(x*(target.mean()-target)))
    if gradient < -1.e-14:
        for _ in range(80):
            q = inverse(theta[0]+theta[1]*x)
            g = np.array([np.mean(q-target),np.mean((q-target)*x)])
            w = q*(1-q)
            h = np.array([[w.mean(),(x*w).mean()],[(x*w).mean(),(x*x*w).mean()]])
            if abs(g).max() < 1.e-10:
                break
            step = np.linalg.solve(h,g)
            old = nll(theta)
            for j in range(50):
                candidate = theta-step*(.5**j)
                if candidate[1]>=0 and nll(candidate)<=old+1.e-14:
                    theta = candidate
                    break
            else:
                raise ArithmeticError('failed to reduce objective')
        else:
            raise ArithmeticError('calibration did not converge')
    before = nll([0.,1.])
    after = nll(theta)
    assert np.isfinite(theta).all() and theta[1]>=0 and after<=before+1.e-10
    return dict(offset=float(theta[0]),slope=float(theta[1]),clip=EPS,
                fitted_frames=len(y),positive=int(y.sum()),before=float(before),after=float(after))


def examples(folder, nets, ref, i):
    assert i in (1,2)
    key = 'valid' if i==1 else 'diag'
    src = folder/ref['records'][i]['folder']
    assert digest(src/'bank.pt')==ref['banks'][i]
    meta = json.loads((src/'index.json').read_text())
    x,y,age,mesh,_ = read(src,START)
    assert relabel([src],y)==ref['labels'][key]
    length = torch.tensor([n for r in meta['trials'] for n in r['length']])
    left = lead(length)
    assert torch.equal(age+left,length.repeat_interleave(length))
    scores = torch.stack([predict(net,x).softmax(1)[:,1] for net in nets],1).numpy()
    task = np.full(len(mesh),-1)
    for j,k in enumerate((6,14,13,8,19)):
        task[mesh.numpy()==k] = j
    assert task.min()>=0
    return dict(index=digest(src/'index.json'),bank=meta['bank']),y.numpy()==1,left.numpy(),age.numpy(),scores,task


def calibrated(scores,tables):
    c,h = np.moveaxis(scores,-1,0)
    return np.stack([transform(c,tables['safety']),transform(h,tables['timing'])],axis=-1)


def train(root):
    folder = root/'rollouts'
    nets,ref,sha = models(folder)
    cfg,_,panel,_,_ = bindings(root,53000)
    assert digest(panel)==cfg['panel']
    dev,diag = [load(folder/ref['records'][i]['folder']/'bank.pt') for i in (1,2)]
    fresh = load(panel)['bank']
    check_disjoint(dev,diag)
    check_disjoint(dev,fresh)
    check_disjoint(diag,fresh)
    source,unsafe,left,age,raw,_ = examples(folder,nets,ref,1)
    eligible = age>0
    risk = eligible&unsafe
    fits = dict(safety=fit(raw[eligible,0],unsafe[eligible]),
                timing=fit(raw[risk,1],left[risk]<=WINDOW))
    current = calibration(unsafe[eligible],left[eligible],raw[eligible])
    corrected = calibration(unsafe[eligible],left[eligible],calibrated(raw[eligible],fits))
    return dict(actor=START,base=FROZEN,timing=sha,window=WINDOW,source=source,curves=fits,
                diagnostics=dict(capped=ref['banks'][2],uncapped=cfg['panel']),
                development=dict(raw=current,adjusted=corrected))


def diagnose(root, fixed):
    record = fixed_input(fixed)
    nets,ref,sha = models(root/'rollouts')
    assert record['source']['bank']==ref['banks'][1] and record['timing']==sha
    source,unsafe,left,age,raw,task = examples(root/'rollouts',nets,ref,2)
    assert source['bank']==record['diagnostics']['capped']
    adjusted = calibrated(raw,record['curves'])
    return dict(actor=START,lock=LOCK,source=source,
                diagnostic=profile(unsafe,left,adjusted,task,age))


def replay(root,it,fixed,reference):
    record = fixed_input(fixed)
    base = json.loads(reference.read_text())
    cfg,_,_,_,_ = bindings(root,it)
    assert record['diagnostics']['uncapped']==cfg['panel']
    assert record['base']==FROZEN and record['window']==WINDOW
    path = root/'balanced20'/f'timing{it}'/'stream.pt'
    raw = load(path)
    assert base['source']==digest(path) and base['features']==raw['features']
    assert base['settings']==raw['config']==build_config(cfg,record['timing'])
    tape, cells = raw['tape'].numpy(),raw['cells'].numpy()
    d = link(tape,cells,raw['starts'],WARM,HORIZON)
    scores = raw['scores'].numpy()
    task = cells[tape[:,:,1]]%5
    adjusted = calibrated(scores,record['curves'])
    c,h = np.moveaxis(adjusted,-1,0)
    alternatives = dict(adjusted_safety=c,adjusted_mixture=combined(c,h),adjusted_product=c*h)
    selected = profile(d['safety'][d['index']],d['remaining'],adjusted[d['t'],d['l']],
                       d['task'][d['index']],d['age'])
    table = {}
    for key in ('4','2'):
        out,budget = allocate(task,tape[:,:,2],scores,scales(),WARM,int(key),alternatives)
        ref = base['comparison'][key]
        assert ref['total']==int(budget.sum()) and ref['by_task']==budget.sum(0).tolist()
        r = coverage(d,out)
        for k,v in ref['covered']['rules'].items():
            assert v==r['rules'][k]
        assert set(r['rules'])==set(alternatives)|{'safety','mixture','product'}
        table[key] = dict(copies=int(budget.sum()),covered=r,
                          all_selected_frames={k:int((a>0).sum()) for k,a in out.items()})
    return dict(iteration=it,source=digest(reference),lock=LOCK,profile=selected,comparison=table)


if __name__=='__main__':
    torch.set_num_threads(3)
    root,action,dest = Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    if action=='fit':
        assert len(sys.argv)==4
        report = train(root)
    elif action=='diag':
        assert len(sys.argv)==5
        report = diagnose(root,Path(sys.argv[4]))
    else:
        assert len(sys.argv)==6 and action in ('53000','54000')
        report = replay(root,int(action),Path(sys.argv[4]),Path(sys.argv[5]))
    with dest.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
