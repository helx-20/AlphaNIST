"""Substep audit and pairing with both ordinary replays using the same Gaussian table."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import torch

from phase_probe import (PLAN,EASE,VIEW,BASE,DESIGN,EVAL,OBSERVER,GUARD,MODEL,KEY,READER,KEYS,INITIAL,
                         AUX,COLS,LANES,BLOCK,panel,scheduled,digest)
from ease_check import geometry,per_mode,verify_material,batches
from case_original import classify
from phase_stats import profile,totals
from case_card import value

SCAN='01025c4a8bdd6c18f276e165774b281fb8a45b33ace4e4c24019deaf69b9d518'
FORMER={'pilot':'5726fc2c5661f38fcd9c4941e5e64b046843a5d35ac6cd7bdcd3046678bfdb49',
        'formal':'ec264e1e9e57cd67836fc7744ab6ed16837d3ace0b816b7397926fa791d39dc3'}


def hashed(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inspect(root,lab,phase,ver,gpu):
    assert phase in FORMER and gpu in ('0','1') and len(ver)==1 and ver.islower()
    assert digest(BASE/'ease_replay.py')==EASE and digest(BASE/'follow_replay.py')==OBSERVER
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'case_replay.py')==READER
    assert digest(BASE/'phase_probe.py')==SCAN and digest(BASE/'PHASE_PLAN_CN.md')==PLAN
    assert digest(BASE/'phase_view.py')==VIEW and digest(BASE/'evaluate.py')==EVAL
    assert digest(root/'sevenScale97'/KEY/'model_100000.pt')==MODEL
    old=BASE/('ease120'+phase+'.json')
    assert digest(old)==FORMER[phase]
    ref=json.loads(old.read_bytes())['proof']
    source=root/'case120ease'/(phase+'a.pt')
    assert hashed(source)==ref['source'] and ref['phase']==phase
    fixed=torch.load(source,map_location='cpu',weights_only=True,mmap=True)['rows']
    path=root/'case120phase'/(phase+ver+'.pt')
    h=hashed(path)
    stem=f'five-phase120{phase}{ver}-8741'
    log=Path(stem+'.log')
    lines=log.read_text(errors='replace').splitlines()
    count=scheduled(phase)
    for l in [f'EVAL_VERIFIED {stem} {gpu}',f'MECH_FINISH {stem} {h}',f'MECH_SAVED {phase} {count} {h}']:
        assert lines.count(l)==1
    a=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
    assert a['collector']==SCAN and (a['eval'],a['reader'],a['guard'])==(EVAL,READER,GUARD)
    assert a['observer']==OBSERVER and a['model']==MODEL and a['design']==DESIGN and a['phase']==phase
    assert (a['view'],a['plan'],a['ease'])==(VIEW,PLAN,EASE)
    assert a['flags']==list(KEYS) and a['initial']==list(INITIAL) and a['cols']==list(COLS) and a['aux']==list(AUX)
    assert len(a['rows'])==count and len(fixed)==3*count
    meter=a['meter']
    assert meter['parts']==8 and meter['decimation']==4 and abs(meter['dt']-.00125)<1.e-8
    assert [x for x in lines if x.startswith('PHASE_TICKS ')]==['PHASE_TICKS [32, 32, 32] 32 32']*count
    calls=[]
    detail=[]
    u=geometry(lab)[0]
    rows=[]
    for j,(b,sig,seed,i,sid) in enumerate(panel(root,phase)):
        if i==0:
            archive=batches(root,seed,'policy')
        old,baseline,reference=next(archive)
        v=a['rows'][j]
        pair={r['m']:r for r in fixed[j*3:j*3+3]}
        assert sorted(pair)==[0,2,4]
        wanted=ref['keys'][j]
        assert v['bank']==wanted['bank']==sig and reference['record']==wanted['reference']
        assert (v['m'],v['seed'],v['block'],v['draw'])==(0,seed+i,seed,wanted['draw'])
        assert v['noise']==wanted['noise'] and torch.equal(v['slots'],sid)
        np.testing.assert_array_equal(sid.numpy(),old['slots'])
        assert torch.equal(v['substeps'],torch.full((375,),32,dtype=torch.int32))
        assert v['substeps'].dtype==torch.int32
        verify_material(v['friction'])
        state=b['state'][sid].numpy()
        task=b['cells'][sid].numpy()%5
        np.testing.assert_array_equal(task,np.arange(LANES)//BLOCK)
        base=per_mode(v,0,state,task,baseline,u)
        flag=classify(v['y'][:,1:].numpy(),base['n'])
        assert np.array_equal(flag==1,v['y'][:,2].numpy())
        p=profile(v['samples'].numpy(),base['n'],v['path'][:,7].numpy(),flag==1)
        p.update(task=task,code=flag)
        cmds=[]
        for k in (0,4):
            other=pair[k]
            assert torch.equal(other['scale'],v['scale']) and v['noise']==other['noise']
            assert torch.equal(other['slots'],v['slots']) and torch.equal(other['friction'],v['friction'])
            # A separate device can change floating-point roundoff. Count it, even below tolerance.
            np.testing.assert_array_equal(other['eps'][other['length'].cumsum(0)-other['length']].numpy(),base['eps'])
            diff=(v['raw']-other['raw']).abs().amax(1)
            np.testing.assert_allclose(v['raw'].numpy(),other['raw'].numpy(),atol=3.e-6,rtol=1.e-6)
            cmds.append([int((diff>0).sum()),float(diff.max())])
            p[str(k)]=classify(other['y'][:,1:].numpy(),other['length'].numpy())
        rows.append(p)
        detail.append(dict(bank=sig,draw=v['draw'],noise=v['noise'],command=cmds,n=int(len(v['path'])),
                           first=hashlib.sha256(base['raw'].tobytes()).hexdigest(),maxerr=float(p['delta'].max())))
        calls.append(f"PHASE_BATCH {j} {seed} {i} 0 {len(v['path'])} {v['y'].sum(0).tolist()}")
    assert len(detail)==count and calls==[l for l in lines if l.startswith('PHASE_BATCH ')]
    proof=dict(model=MODEL,plan=PLAN,meter=meter,collector=SCAN,view=VIEW,archive=h,device=int(gpu),phase=phase,
               eval=EVAL,guard=GUARD,observer=OBSERVER,design=DESIGN,prior=ref['source'],prior_summary=FORMER[phase],
               log=digest(log),rows=detail,algorithm=digest(BASE/'phase_stats.py'),checker=digest(Path(__file__)))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},proof


def summarize(p,proof):
    panels=totals(p)
    joint={}
    for k in ('0','4'):
        y=p[k]
        z=p['code']
        idx=y*5+z
        tab=np.bincount(idx,minlength=25).reshape(5,5)
        inside=np.bincount(idx[p['inside']>50],minlength=25).reshape(5,5)
        assert (tab>=inside).all() and tab.sum()==len(y)
        assert tab[1].sum()==(y==1).sum() and tab[:,1].sum()==panels['-1']['force']['n']
        joint[k]=dict(all=tab,internal=inside)
    return value(dict(proof=proof,panels=panels,prior_to_observed=joint))


if __name__=='__main__':
    torch.set_num_threads(2)
    obj=summarize(*inspect(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:6]))
    with Path(sys.argv[6]).open('x') as f:
        json.dump(obj,f,separators=(',',':'),allow_nan=False,sort_keys=True)
        f.write('\n')
    print(obj['proof']['meter'])
    for k,t in obj['panels']['-1'].items():
        print(k,t['n'],t['peak'],t['before'],t['run'],t['phases'][7::8],t['maxdelta'])
