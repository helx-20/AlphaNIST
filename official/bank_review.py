"""Bank-parallel validation. All six processes for a given trial use one physical device."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from bank_probe import PINS,ENGINE,MODES,MODEL,BASE,BLOCK,LANES,KEYS,INITIAL,COLS,AUX,digest,scheduled
from ease_check import verify_material,per_mode,geometry,batches,SEEDS
from case_card import value
from solve_review import sig,compare,summary,engine_checks,ORIGINAL,CHECK,reduce_pair
CAPTURE='5d46bb31411937308400c78f090df0549ba2014bf45071ed58e3aa6782b05c44'
PARENT='f5e798d47994c1200839686ce9203e4b523c62ebbdf79cd578f45e72d5fd0023'


def bank(root,bid,arm,rep,ver):
    phase=f'f{bid}'
    gpu=1+bid
    assert 0<=bid<5 and arm in MODES and rep in ('1','2')
    board='NVIDIA GeForce RTX 4090'+(' D' if bid else '')
    key=phase+arm+rep+ver
    log=Path(f'five-band120{key}-8741.log')
    file=root/'case120band'/(key+'.pt')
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
    assert eng['engine']==ENGINE and MODES[arm]==(eng['solver'],eng['skip'])
    assert eng['sort'] is False and (eng['capacity'],eng['rigid'])==(90000000,5000000)
    assert [x for x in lines if x.startswith('SOLVE_CONTACTS ')]==['SOLVE_CONTACTS 5000000 90000000 0']*2
    assert len([x for x in lines if x.startswith('SOLVE_ENGINE ')])==2
    bit=eng['bit']
    assert bit>0 and bit&(bit-1)==0 and len(eng['mask'])==2
    assert all(bool(m&bit)==eng['skip'] for m in eng['mask'])
    expected=[]
    for j,r in enumerate(w['rows'],8*bid):
        assert r['j']==j and r['draw']==121600+j
        b=SEEDS[j//8]
        expected.append(f"SOLVE_BATCH {j} {b} {j%8} {len(r['path'])} {r['y'].sum(0).tolist()}")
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
    anchor=rows['n1']
    sha=anchor['noise']
    assert isinstance(sha,str) and len(sha)==64 and int(sha,16)>0
    same=sha==ref['noise']
    if identical_device:
        assert same
    for r in rows.values():
        assert r['draw']==ref['draw'] and r['noise']==sha
        assert sig(r['raw'])==ref['first']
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
        checks[i+'_'+j]=int(n.sum())
    assert len(checks)==15
    return dict(digest=sha,prior_match=same,steps=checks)


def run(root,lab,phase,ver):
    assert phase=='formal' and digest(BASE/'solve_review.py')==PARENT
    assert digest(BASE/'bank_probe.py')==CAPTURE and digest(BASE/'ease_check.py')==CHECK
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
    store={k:[] for k in MODES}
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
        paired=paired_noise({k:v[j] for k,v in rows.items()},ref,j//8==0)
        first={}
        init={}
        for key,group in rows.items():
            r=group[j]
            assert (r['block'],r['seed'],r['j'],r['bank'])==(seed,seed+i,j,bank_sig)
            assert np.array_equal(slots,r['slots'].numpy())
            assert (r['draw'],r['noise'])==(ref['draw'],paired['digest'])
            assert torch.equal(r['scale'],rows['n1'][0]['scale']) and sig(r['friction'])==ref['friction']
            verify_material(r['friction'])
            per_mode(r,0,state,task,baseline,geometry_ref)
            first[key]=sig(r['raw'])
            init[key]=r['initial']
        for arm in MODES:
            store[arm].append(compare(rows[arm+'1'][j],rows[arm+'2'][j]))
        batches_meta.append(dict(j=j,initial=init,first=first,source=ref,paired=paired))
    assert len({v['paired']['digest'] for v in batches_meta})==40
    result={}
    for arm,tables in store.items():
        rec={k:np.concatenate([v[k] for v in tables]) for k in tables[0]}
        result[arm]=rec
        assert len(rec['u'])==scheduled(phase)*LANES
    main,effect=summary(result)
    for arm in MODES:
        a,b=arm+'1',arm+'2'
        x=main[arm]
        x['by_bank']=[reduce_pair(result[arm],np.arange(x['n'])//(LANES*8)==i) for i in range(5)]
        assert sum(m['flip'] for m in x['by_bank'])==x['flip']
        x['initial_obs_change']=sum(m['initial'][a]!=m['initial'][b] for m in batches_meta)
        x['first_change']=sum(m['first'][a]!=m['first'][b] for m in batches_meta)
        x['earlier_same']=[sum(m['first'][r]==m['source']['first'] for m in batches_meta) for r in (a,b)]
        for j,c in enumerate(store[arm]):
            if batches_meta[j]['first'][a]==batches_meta[j]['first'][b]:
                assert not (c['command']==1).any()
        assert sum(x['bins']['command'][1:])<=x['n']
    return value(dict(phase=phase,boards=[1,2,3,4,5],version=ver,collector=CAPTURE,review=digest(Path(__file__)),
                      checks=CHECK,prior=ORIGINAL[phase],inputs=PINS,model=MODEL,records=records,
                      batches=batches_meta,panels=main,effect=effect))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]),sort_keys=True,
                     separators=(',',':'),allow_nan=False))
