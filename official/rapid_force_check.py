"""Check every measured interval, fixed state, input action and end-of-action force."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from rapid_replay import (PROVENANCE, PIN, PIPELINE, BASE, MODEL, DESIGN, ENGINE, BANK,
                          specs, args, scheduled, digest, source, KEYS, COLS, BLOCK, LANES)
from reset_review import arrays, step
from guard import limits
from case_pads import geometry, gripper
from case_card import value
from rapid_stats import stats, classify

SCAN = 'd128c795112fac29213bf185c9f7eea31c73ad59dcd766be69717ef5d3e2e0c3'


def verify(root, phase, letter, gpu, arm, rep):
    v = phase+arm+rep+letter
    filename = root/'case120rapid'/(v+'.pt')
    assert args(filename) == (phase,arm,rep,letter)
    stem = 'five-rapid120'+v+'-8741'
    log = Path(stem+'.log')
    lines = log.read_text(errors='replace').splitlines()
    sha = digest(filename)
    n = scheduled(phase)
    every, dt, ahead = specs(arm)
    calls = [32//(every or 8),32,0,0]
    for event in (f'EVAL_VERIFIED {stem} {gpu}', f'MECH_FINISH {stem} {sha}',
                  f'RAPID_ROUTE {arm} {rep} {every} {dt} {ahead} {PIPELINE}', f'MECH_SAVED {phase} {n} {sha}',
                  f'DT_VERIFIED {arm} {rep} {n} {calls[0]} 32 0 0'):
        assert lines.count(event) == 1, (stem, event)
    assert sum(w.startswith('RAPID_BATCH ') for w in lines) == n
    x = torch.load(filename,map_location='cpu',weights_only=True,mmap=True)
    assert len(x['rows']) == n and x['files'] == PROVENANCE and x['collector'] == SCAN
    assert (x['phase'],x['arm'],x['rep'],x['ver']) == (phase,arm,rep,letter)
    assert x['engine']==ENGINE and x['pipeline']==PIPELINE and x['geom']==PIN
    assert (x['period'],x['forecast']) == (dt, ahead)
    assert x['model']==MODEL and x['design']==DESIGN
    assert x['flags']==list(KEYS) and x['cols']==list(COLS)
    cfg=x['setup']
    assert cfg['parts']==8 and cfg['decimation']==4 and cfg['every']==every and cfg['dt']==.00125
    return x,dict(source=sha,log=digest(log),calls=calls,setup=cfg,dt=dt,forecast=ahead)


def review(root, lab, phase, letter, gpu):
    assert gpu in ('0','1') and phase in ('pilot','formal')
    assert len(letter)==1 and 'a'<=letter<='z'
    assert digest(BASE/'rapid_replay.py') == SCAN
    assert all(digest(BASE/k)==v for k,v in PROVENANCE.items())
    assert digest(root/'target20'/'pool62'/'shared.pt')==BANK
    labels=['a1','e1'] if phase=='pilot' else [k+'1' for k in 'abcde']+[k+'2' for k in 'edcba']
    data, logs = {}, {}
    for k in labels:
        data[k],logs[k] = verify(root,phase,letter,gpu,*k)
    assert len(set(v['log'] for v in logs.values()))==len(labels)
    assert len(set(v['source'] for v in logs.values()))==len(labels)
    check = {k:[] for k in labels}
    cfg=limits('cpu',.9)
    gl=geometry(lab)[0]
    lim=arrays(data['a1']['rows'][0]['row'],'limit')
    group, units=[], []
    worst = 0.
    for j, (b,sig,seed,i,src,cmd,ref) in enumerate(source(root,phase)):
        st=b['state'][src].numpy()
        t=b['cells'][src].numpy()%5
        np.testing.assert_array_equal(t,np.arange(LANES)//BLOCK)
        hand=gripper(st,t,gl)[0]
        group.append((j//8)*5+t)
        assert src.min()>=0 and src.max()<8192
        units.append((j//8)*8192+src.numpy())
        for k in labels:
            assert data[k]['source']==ref
            w=data[k]['rows'][j]
            assert (w['j'],w['bank'],w['base'],w['seed'])==(j,sig,seed,seed+i)
            assert torch.equal(w['slots'],src) and w['calls']==logs[k]['calls']
            r=step(w['row'],hand,cmd,st,lim,cfg)
            m=arrays(w,'samples')
            z=classify(m)
            np.testing.assert_array_equal(z[:,0],r['y'][:,2])
            np.testing.assert_allclose(m[:,-1],r['post'][:,7],atol=.002,rtol=2.e-5)
            worst=max(worst,float(np.abs(m[:,-1]-r['post'][:,7]).max()))
            check[k].append(z)
    group, units=np.concatenate(group),np.concatenate(units)
    assert len(group)==len(units)==scheduled(phase)*LANES
    proof=dict(phase=phase,ver=letter,gpu=int(gpu),model=MODEL,design=DESIGN,archive=ref,
               geom=PIN,logs=logs,scan=SCAN,checker=digest(Path(__file__)),stats=digest(BASE/'rapid_stats.py'),
               n=len(group),steps=32*len(group)*len(labels),max_abs=worst)
    arrays_by_key={k:np.concatenate(v) for k,v in check.items()}
    if phase=='pilot':
        return dict(proof=proof,counts={k:v.sum(0).tolist() for k,v in arrays_by_key.items()})
    assert len(np.unique(units))==37530 and len(group)==102400
    assert np.array_equal(np.bincount(group),np.full(25,4096))
    return dict(proof=proof,result=stats(arrays_by_key,units,group))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        x=review(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
        print(json.dumps(value(x),sort_keys=True,allow_nan=False))
