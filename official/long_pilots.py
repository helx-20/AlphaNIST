"""Audit four short, two-refresh engineering pilots without entering trial selection."""
import json
from pathlib import Path
import sys

from five_development import ORDERS
from paired_pilot import CHECKS,pilot
from parallel_report import signature,compact
from search_training import run
from search_trial import Trial
from seed_jobs import PINS
from state_risk import digest

CODE={
    17:('strengthFullCode.json','41c747a32bb20ba434076e4eb8eb979548a390028d8fa412448d50dfa1c37722'),
    18:('attest-8c944eb/manifest.json','bd376f004fc35a97aa3ad7bb8861968ceb7587206f2b7a7433ce4a64fc375ba8'),
}


def check(w,t,r,base):
    assert t.name in ORDERS[w] and t.name==r['name'] and t.stem==r['stem']
    assert t.first==966 and t.updates==r['updates']==128 and r['arm']=='control'
    assert r['total']['steps']==33554432 and r['model']['sha']!=base['model']['sha']
    assert signature(r)==signature(base) and r['initial_lr']==base['initial_lr']
    m=compact(r)
    assert m['prefix_copies']==m['prefix_events']==0 and r['proposal_mix']==.5
    assert r['half_life_updates']==900
    for q in r['ranks']:
        history=q['history']
        assert [b['first'] for b in history]==[0,1950,3550]
        assert history[0]['min_ratio']==history[0]['max_ratio']==1.
        for band in history[1:]:
            assert 0<band['min_ratio']<1<band['max_ratio']<=2.
    if w==17:
        m=pilot(t,r,base)
    else:
        assert w==18 and r['rank_by']=='any' and r['stratum_prior']==r['slot_prior']==32
        assert r['variance_factor'] is (t.name=='bandvar')
        m.update({k:r[k] for k in ('proposal_mix','half_life_updates','rank_by','stratum_prior','slot_prior','variance_factor')})
    return m


def asset_attempt():
    """A stalled asset metadata lookup preceded the bandvar smoke, with zero updates."""
    manifest=Path('fixedNistAssets.sha256')
    assert digest(manifest)=='90ae7497fa985f792dc8803e37730b703d9e2d4fc9c61fb8605df393fadb4213'
    entries=[s.split('  ',1) for s in manifest.read_text().splitlines()]
    assert len(entries)==len(set(p for _,p in entries))==56
    assert all(digest(Path(p))==sha for sha,p in entries)
    old=Path('SearchBandvarS966U128.log.assetWait')
    assert digest(old)=='f40da784d78715b884212e45cc558c351e241675a1b16f857044cfe59d1eb017'
    lines=old.read_text().splitlines()
    assert not any(s.startswith(('SEARCH_START ','TARGET_START ','AUDIT ','VERIFIED ','TRAIN_END ')) for s in lines)
    warnings=sum('Asset server did not respond' in s for s in lines)
    assert warnings>=8
    active=Path('SearchBandvarS966U128.log').read_text().splitlines()
    assert not any('Asset server did not respond' in s for s in active)
    assert sum(s.startswith('TARGET_START ') for s in active)==2
    assert sum(s.startswith('AUDIT ') for s in active)==128
    previous=Path('SearchBandlongS966U128.log').read_text().splitlines()
    paths=[s.rsplit(" from '",1)[-1][:-2] for s in previous if 'Loading local copy of remote asset' in s]
    assert sorted(paths)==sorted([p for _,p in entries]*2)
    return dict(arm='bandvar',stalled_log=digest(old),warnings=warnings,stalled_updates=0,
                reused_catalog=True,asset_manifest=digest(manifest),assets=len(entries))


def build(root):
    name,sha=CHECKS[128]
    p=Path(Trial(name,966,128).stem+'.json')
    assert digest(p)==sha
    base=json.loads(p.read_bytes())
    assert digest(p.with_suffix('.log'))==base['log']
    result={}
    for w,(file,stamp) in CODE.items():
        path=Path(file)
        assert digest(path)==stamp
        commit=json.loads(path.read_bytes())['commit']
        assert commit==PINS[w][1]
        for m in ORDERS[w]:
            t=Trial(m,966,128)
            saved=Path(t.stem+'.json')
            r=json.loads(saved.read_bytes())
            assert r==json.loads(json.dumps(run(root/'target20',t),allow_nan=False))
            row=check(w,t,r,base)
            line=Path('pre-'+t.stem+'.log').read_text().splitlines()[0]
            assert line.split()[:2]==['CODE_OK',commit]
            proof=Path(f'advantage{m.capitalize()}966U128.json')
            a=json.loads(proof.read_bytes())
            assert a['proof']==digest(saved) and a['model']==r['model']['sha']
            assert a['summary']['worker_updates']==256
            row.update(wave=w,commit=commit,source=stamp,training=digest(saved),advantage=digest(proof))
            result[m]=row
    assert len({v['model']['sha'] for v in result.values()})==4
    return dict(engineering_only=True,reference=sha,records=result,initialization=asset_attempt())


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2,allow_nan=False))
