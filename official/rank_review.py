"""Post-reduction sorting compared to same-GPU solver-only, using all paired trials."""
import hashlib,json,sys
from pathlib import Path
import torch,numpy as np
from rank_probe import PINS,ENGINE,MODES,MODEL,BASE,BLOCK,LANES,KEYS,INITIAL,COLS,AUX,digest,scheduled
from solve_review import pick,compare,reduce_pair,pairwise,sig,geometry,batches,SEEDS,verify_material,per_mode,value
from solve_outcomes import summaries,compare as delta

CAPTURE='73f38f4ee72b7b8e7fe045a2cb68e3c638c51eb65e2d3696a2c98d9aeaedc2e1'

def load_sorted(root,phase,arm,rep,ver,gpu):
    key=phase+arm+rep+ver
    log=Path(f'five-rank120{key}-8741.log')
    file=root/'case120rank'/(key+'.pt')
    name=log.stem
    lines=log.read_text(errors='replace').splitlines()
    with file.open('rb') as h:
        checksum=hashlib.file_digest(h,'sha256').hexdigest()
    for line in [f'EVAL_VERIFIED {name} {gpu}',f'MECH_FINISH {name} {checksum}',
                 f'MECH_SAVED {phase} {scheduled(phase)} {checksum}']:
        assert lines.count(line)==1
    w=torch.load(file,mmap=True,map_location='cpu',weights_only=True)
    assert w['collector']==CAPTURE and w['model']==MODEL and w['pins']==PINS
    assert [w[x] for x in ('phase','arm','rep','ver')]==[phase,arm,rep,ver]
    assert [w[x] for x in ('initial','flags','cols','aux')]==list(map(list,(INITIAL,KEYS,COLS,AUX)))
    assert len(w['rows'])==scheduled(phase)
    eng=w['engine']
    assert eng['engine']==ENGINE and MODES[arm]==(eng['solver'],eng['skip'])
    assert eng['sort'] is False and (eng['capacity'],eng['rigid'])==(90000000,5000000)
    assert [x for x in lines if x.startswith('RANK_CONTACTS ')]==['RANK_CONTACTS 5000000 90000000 0']*2
    assert len([x for x in lines if x.startswith('RANK_ENGINE ')])==2
    bit=eng['bit']
    assert bit>0 and bit&(bit-1)==0 and len(eng['mask'])==2
    assert all(bool(m&bit)==eng['skip'] for m in eng['mask'])
    expected=[]
    for j,r in enumerate(w['rows']):
        b=SEEDS[j//8]
        expected.append(f"RANK_BATCH {j} {b} {j%8} {len(r['path'])} {r['y'].sum(0).tolist()}")
    assert [s for s in lines if s.startswith('RANK_BATCH ')]==expected
    assert len(set(s for s in lines if s.startswith('RANK_ENGINE ')))==1
    assert w['sorted_final'] is True and arm=='d' and len(w['audits'])==len(w['rows'])
    audit=w['audits']
    expected=[]
    for i,t in enumerate(audit):
        n=t['n']
        assert 0<n<=5000000 and 0<=t['moved']<=n and 0<=t['same_key']<n
        assert t['columns'] in (list(range(10)),list(range(13)))
        assert len(t['before'])==len(t['after'])==64
        expected.append(f"SORT_AUDIT {i} {n} {t['moved']} {t['same_key']}")
    assert expected==[s for s in lines if s.startswith('SORT_AUDIT ')]
    assert sum(t['moved'] for t in audit)>0
    return w['rows'],dict(source=checksum,log=digest(log),engine=eng,audits=audit)


def elapsed(key):
    log=Path('five-'+key+'-8741.log')
    t,=[float(row.split()[2]) for row in log.read_text(errors='replace').splitlines() if row.startswith('Training time:')]
    assert t>0
    return t


def run(root,lab,phase,ver):
    assert phase=='pilot' and len(ver)==1 and ver.islower()
    assert digest(BASE/'rank_probe.py')==CAPTURE and all(digest(BASE/k)==v for k,v in PINS.items())
    assert digest(BASE/'solve_review.py')=='f5e798d47994c1200839686ce9203e4b523c62ebbdf79cd578f45e72d5fd0023'
    first=BASE/'solve120pilot.json'
    z=json.loads(first.read_bytes())
    assert z['phase']==phase and z['gpu']==1 and z['model']==MODEL
    spec=geometry(lab)[0]
    rows={}
    records={}
    for rep in '12':
        key='d'+rep
        rows[key],p=pick(root,phase,'d',rep,z['version'],'1')
        assert value(p)==z['records'][key]
        rows['r'+rep],q=load_sorted(root,phase,'d',rep,ver,'1')
        assert q['engine']==p['engine']
        p['seconds']=elapsed('solve120pilot'+key+z['version'])
        q['seconds']=elapsed('rank120pilot'+key+ver)
        records[key]=p
        records['r'+rep]=q
    data={k:[] for k in 'dr'}
    seed=SEEDS[0]
    path=root/'fiveBanks'/str(seed)/'bank.pt'
    src=torch.load(path,weights_only=True,map_location='cpu')
    originals=batches(root,seed,'policy')
    assert len(z['batches'])==2
    for j,t in enumerate(z['batches']):
        ref=t['source']
        old,baseline,proof=next(originals)
        slots=np.asarray(old['slots'])
        task=src['cells'].numpy()[slots]%5
        state=src['state'].numpy()[slots]
        assert np.array_equal(task,np.arange(LANES)//BLOCK)
        assert digest(path)==ref['bank']==proof['bank'] and ref['reference']==proof['record']
        for key,group in rows.items():
            r=group[j]
            assert (r['block'],r['seed'],r['j'],r['bank'])==(seed,seed+j,j,digest(path))
            assert np.array_equal(slots,r['slots'].numpy())
            assert (r['draw'],r['noise'])==(ref['draw'],ref['noise'])
            assert torch.equal(r['scale'],rows['d1'][0]['scale']) and sig(r['friction'])==ref['friction']
            verify_material(r['friction'])
            per_mode(r,0,state,task,baseline,spec)
        for group in 'dr':
            data[group].append(compare(rows[group+'1'][j],rows[group+'2'][j]))
    panels={}
    pairs={}
    sets={}
    for tag,d in data.items():
        v={k:np.concatenate([z[k] for z in d]) for k in d[0]}
        assert v['u'].size==5120
        rows2=np.stack([v['u'],v['v']],-1).reshape(1,2,5,BLOCK,2).transpose(0,2,1,3,4).reshape(1,5,-1,2)
        sets[tag]=rows2
        r=reduce_pair(v,np.ones(5120,bool))
        r['flips']=reduce_pair(v,v['flip'])
        r['summary']=summaries(rows2)
        assert np.array_equal(r['table'],r['summary']['table'])
        panels[tag]=r
        pairs[tag]=v
    assert all(value(val)==z['panels']['d'][k] for k,val in panels['d'].items() if k!='summary')
    effect={k:pairwise(pairs['d'][k]!=0,pairs['r'][k]!=0) for k in ('flip','time','early','sensor','command','force','large','initial')}
    diff,joined=delta(sets['r'],sets['d'])
    assert joined['net'][3]==effect['flip']['delta']
    return value(dict(phase=phase,base=digest(first),version=ver,gpu=1,review=digest(Path(__file__)),
                pins=PINS,capture=CAPTURE,records=records,panels=panels,effect=effect,net=joined))

if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]),sort_keys=True,allow_nan=False,indent=2))
