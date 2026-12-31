"""Verify clock-path trajectories, full common action noise and final force flags, then count transitions."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from bank_probe import scheduled
from clock_path import PINS,ENGINE,MODES,MODEL,BASE,BLOCK,LANES,KEYS,INITIAL,COLS,AUX,digest,timings,GPU
from ease_check import verify_material,per_mode,geometry,batches,SEEDS
from case_card import value
from solve_review import sig,ORIGINAL,CHECK
from clock_pairs import result,analyze
CAPTURE='837f9a03b90181a8021b3db5f05ba5de0437aaabe00b44675e384daef71518c2'
PARENT='f5e798d47994c1200839686ce9203e4b523c62ebbdf79cd578f45e72d5fd0023'
LIB='d75ccb792e892500afc74dfd272e1fa7ed8dd431d0a04172a22a08546f81f840'
BOOT='fccf1fdbdb398b39711428b52bfacdb7badd685c249cbf270ddcd93ba77804ce'


def engine_checks(records):
    assert sorted(records)==[a+n for a in MODES for n in '12']
    ref=records['a1']['engine']
    for name,r in records.items():
        k=name[0]
        assert r['engine']==dict(ref,period=timings(k)[0],decimation=MODES[k])
        assert ref['solver_dt']==.00125 and not any(ref[v] for v in ('solver','sort','skip'))


def bank(root,bid,arm,rep,ver):
    phase=f'f{bid}'
    gpu=GPU[bid]
    assert 0<=bid<5 and arm in MODES and rep in ('1','2')
    board='NVIDIA GeForce RTX 4090 D'
    key=phase+arm+rep+ver
    log=Path(f'five-clock120{key}-8741.log')
    file=root/'case120clock'/(key+'.pt')
    name=log.stem
    lines=log.read_text(errors='replace').splitlines()
    with file.open('rb') as h:
        checksum=hashlib.file_digest(h,'sha256').hexdigest()
    for line in [f'EVAL_VERIFIED {name} {gpu}',f'MECH_FINISH {name} {checksum}',
                 f'MECH_SAVED {phase} {8} {checksum}']:
        assert lines.count(line)==1
    w=torch.load(file,mmap=True,map_location='cpu',weights_only=True)
    assert w['collector']==CAPTURE and w['model']==MODEL and w['pins']==PINS
    assert [w[x] for x in ('phase','arm','rep','ver')]==[phase,arm,rep,ver]
    assert [w[x] for x in ('initial','flags','cols','aux')]==list(map(list,(INITIAL,KEYS,COLS,AUX)))
    assert len(w['rows'])==8
    assert w['ordinal']==gpu and w['device']==board
    assert len([s for s in lines if s.startswith('MECH_DEVICE '+board+',')])==1
    eng=w['engine']
    assert eng['engine']==ENGINE and (False,False)==(eng['solver'],eng['skip'])
    assert eng['solver_dt']==.00125 and eng['period']==timings(arm)[0] and eng['decimation']==MODES[arm]
    assert eng['sort'] is False and (eng['capacity'],eng['rigid'])==(90000000,5000000)
    assert [x for x in lines if x.startswith('SOLVE_CONTACTS ')]==['SOLVE_CONTACTS 5000000 90000000 0']*2
    assert len([x for x in lines if x.startswith('SOLVE_ENGINE ')])==2
    bit=eng['bit']
    assert bit>0 and bit&(bit-1)==0 and len(eng['mask'])==2
    assert all(bool(m&bit)==eng['skip'] for m in eng['mask'])
    expected=[]
    ticks=[]
    for j,r in enumerate(w['rows'],8*bid):
        assert r['j']==j and r['draw']==121600+j
        assert r['calls']==timings(arm)[1]
        ticks.append('CONTACT_TICKS '+' '.join(map(str,[j]+r['calls'])))
        b=SEEDS[j//8]
        expected.append(f"SOLVE_BATCH {j} {b} {j%8} {len(r['path'])} {r['y'].sum(0).tolist()}")
    assert [s for s in lines if s.startswith('CONTACT_TICKS ')]==ticks
    assert [s for s in lines if s.startswith('SOLVE_BATCH ')]==expected
    assert len(set(s for s in lines if s.startswith('SOLVE_ENGINE ')))==1
    return w['rows'],dict(source=checksum,log=digest(log),engine=eng,device=board,ordinal=gpu,seed=SEEDS[bid])


def pick(root,phase,arm,rep,ver):
    assert phase=='formal' and len(ver)==5 and ver.isascii() and ver.isalpha() and ver.islower()
    rows=[]
    parts=[]
    for i,c in enumerate(ver):
        data,meta=bank(root,i,arm,rep,c)
        rows.extend(data)
        parts.append(meta)
    assert all(a['engine']==parts[0]['engine'] for a in parts)
    return rows,dict(parts=parts,engine=parts[0]['engine'])


def paired_noise(rows,ref,identical_device):
    # Compare every pair. The third or later stream may extend beyond both of the first two.
    from itertools import combinations
    from tape_check import seq
    assert set(rows)=={k+n for k in MODES for n in '12'}
    anchor=rows['a1']
    sha=anchor['noise']
    assert isinstance(sha,str) and len(sha)==64 and int(sha,16)>0
    same=sha==ref['noise']
    if identical_device:
        assert same
    for r in rows.values():
        assert r['draw']==ref['draw'] and r['noise']==sha
        assert r['raw'].shape==(LANES,8)
        n=r['length'].numpy()
        assert n.ndim==1 and n.min()>0 and n.max()<=375 and r['eps'].shape==(n.sum(),8)
    checks={}
    for i,j in combinations(sorted(rows),2):
        l,r=rows[i],rows[j]
        x=l['length'].numpy()
        y=r['length'].numpy()
        assert x.shape==y.shape
        n=np.minimum(x,y)
        a,b=seq(x.cumsum()-x,n),seq(y.cumsum()-y,n)
        assert np.array_equal(l['eps'].numpy()[a],r['eps'].numpy()[b])
        checks[i+'_'+j]=dict(common=int(n.sum()),first=int((l['raw']!=r['raw']).any(1).sum()))
    assert len(checks)==15
    return dict(digest=sha,prior_match=same,steps=checks)


def run(root,lab,phase,ver):
    assert phase=='formal' and digest(BASE/'solve_review.py')==PARENT
    assert digest(BASE/'rapid_stats.py')==BOOT and digest(BASE/'clock_pairs.py')==LIB
    assert digest(BASE/'clock_path.py')==CAPTURE and digest(BASE/'ease_check.py')==CHECK
    assert all(digest(BASE/k)==v for k,v in PINS.items())
    old_file=BASE/f'ease120{phase}.json'
    assert digest(old_file)==ORIGINAL[phase]
    history=json.loads(old_file.read_bytes())['proof']
    assert history['phase']==phase and history['model']==MODEL and history['batches']==scheduled(phase)
    rows={}
    records={}
    for arm in MODES:
        for rep in '12':
            k=arm+rep
            rows[k],records[k]=pick(root,phase,arm,rep,ver)
    engine_checks(records)
    batches_meta=[]
    geometry_ref=geometry(lab)[0]
    store={k:[] for k in rows}
    starts=[]
    layers=[]
    for j,ref in enumerate(history['keys']):
        seed=SEEDS[j//8]
        i=j%8
        if i==0:
            bank=root/'fiveBanks'/str(seed)/'bank.pt'
            bank_sig=digest(bank)
            src=torch.load(bank,weights_only=True,map_location='cpu')
            originals=batches(root,seed,'policy')
        old,baseline,proof=next(originals)
        slots=np.asarray(old['slots'])
        task=src['cells'].numpy()[slots]%5
        state=src['state'].numpy()[slots]
        assert np.array_equal(task,np.arange(LANES)//BLOCK)
        assert bank_sig==ref['bank']==proof['bank'] and ref['reference']==proof['record']
        paired=paired_noise({k:v[j] for k,v in rows.items()},ref,False)
        first={}
        init={}
        for key,group in rows.items():
            r=group[j]
            assert (r['block'],r['seed'],r['j'],r['bank'])==(seed,seed+i,j,bank_sig)
            assert np.array_equal(slots,r['slots'].numpy())
            assert (r['draw'],r['noise'])==(ref['draw'],paired['digest'])
            assert torch.equal(r['scale'],rows['a1'][0]['scale']) and sig(r['friction'])==ref['friction']
            verify_material(r['friction'])
            per_mode(r,0,state,task,baseline,geometry_ref)
            first[key]=sig(r['raw'])
            init[key]=r['initial']
            store[key].append(result(r['y'].numpy(),r['length'].numpy()))
        starts.append(slots.astype(np.int64)+100000*(j//8))
        layers.append(task.astype(np.int64)+5*(j//8))
        batches_meta.append(dict(j=j,initial=init,first=first,source=ref,paired=paired))
    assert len({v['paired']['digest'] for v in batches_meta})==40
    data={k:np.concatenate(v) for k,v in store.items()}
    z=analyze(data,np.concatenate(starts),np.concatenate(layers))
    assert z['n']==102400 and z['stats']['units']==37530 and z['family']==18
    keys=sorted(batches_meta[0]['paired']['steps'])
    first_change={k:sum(m['paired']['steps'][k]['first'] for m in batches_meta) for k in keys}
    return value(dict(phase=phase,boards=list(GPU),version=ver,collector=CAPTURE,review=digest(Path(__file__)),
                      checks=CHECK,prior=ORIGINAL[phase],inputs=PINS,model=MODEL,records=records,
                      batches=batches_meta,first_changes=first_change,result=z,lib=LIB,boot=BOOT))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]),sort_keys=True,
                     separators=(',',':'),allow_nan=False))
