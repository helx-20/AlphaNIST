"""Apply the precommitted fixed-proposal order, before looking at any five-bank outcomes."""
from math import isfinite


def direction(row):
    for metric in ('raw','adam'):
        l,h=row[metric]['joint']
        assert isfinite(l) and isfinite(h) and l<h
    raw,adam=(row[k]['joint'] for k in ('raw','adam'))
    if raw[1]<0 and adam[0]<=0:
        return 'pass'
    if raw[0]>0 and adam[1]>=0:
        return 'reverse'
    return 'unresolved'


def choose(ten,paired,direct,shift):
    status={'ten_paired':direction(ten['reverse']),'ten_direct':direction(ten['none'])}
    if status['ten_paired']!='pass' or status['ten_direct']=='reverse':
        return dict(train=False,selected=None,stop='ten',evidence=status)
    status.update(slot_on_ten=direction(paired['ten']['deciles']),
                  slot_on_slot=direction(paired['slot']['deciles']),
                  slot_vs_original=direction(paired['slot']['original']),
                  direct_ten=direction(direct['vs_ten_0']),direct_risk=direction(direct['vs_risk_0']))
    use_slot=(all(status[k]=='pass' for k in ('slot_on_ten','slot_on_slot','slot_vs_original'))
              and all(status[k]!='reverse' for k in ('direct_ten','direct_risk')))
    law='slot' if use_slot else 'ten'
    status['within']=direction(direct['within_32'] if use_slot else ten['within32'])
    if status['within']!='pass':
        return dict(train=False,selected=law,stop='split',evidence=status)
    status.update(current80=direction(shift[law]['current']),uniform80=direction(shift[law]['uniform']))
    veto='reverse' in (status['current80'],status['uniform80'])
    return dict(train=not veto,selected=law,stop='transfer' if veto else None,evidence=status)


def family(s,size,seed,names):
    import numpy as np
    assert s.get('valid',s.get('defined')) is True and s.get('invalid',0)==0
    assert s.get('draws',s.get('reps'))==10000 and s['seed']==seed and s['family']==size
    assert isfinite(s['critical']) and s['critical']>0
    assert len(names)*2==size and len(set(names))==len(names)
    for keys in names:
        item=s['rows']
        for k in keys:
            item=item[k]
        direction(item)
        for axis in ('raw','adam'):
            r=item[axis]
            v=r.get('value',r.get('relative'))
            sd=r.get('sd',r.get('se'))
            assert isfinite(v) and isfinite(sd) and sd>0
            h=s['critical']*sd
            np.testing.assert_allclose(r['joint'],[v-h,v+h],rtol=1.e-11,atol=1.e-13)
    return s['rows']


def validate(folder):
    import numpy as np
    from stream_note import digest,match
    from cut_verify import inspect
    from drift_fork_verify import validate as audit
    from drift_order import IDENTITY,PARENT
    from drift_read import CODE
    from proposal_interaction import NAMES as ten_names
    from cut_stats import DIRECT
    from fixed_laws import FIXED
    from fixed_replay import PINS
    from fixed_shift import analyze,NAMES
    from proposal_draw import evidence
    files={f:digest(folder/f) for f in ('proposal76formal.json','cutTen80.json','cut80formal.json',
                                        'drift76formal.json','fixedShift80.json')}
    a=evidence(folder/'proposal76formal.json',files['proposal76formal.json'])
    b,_=inspect(folder)
    _,_,_,d=audit(folder)
    e=evidence(folder/'fixedShift80.json',files['fixedShift80.json'])
    assert e['source']==files['drift76formal.json'] and e['center']==d['center']['sha']
    assert e['code']==CODE and e['parent']==PARENT and tuple(e['identity'])==IDENTITY
    assert e['window']==d['window'] and e['files']==PINS and e['records']==576
    assert e['hashes']==dict(current='f329eb54c7af77b6d5a6b5f93483525123b1ef8e54cc95878c0129f44944a502',
                             uniform='f1ae716ff5e98af28e694e2b2feb7db903e9a9e66e970799a3f285edc429831a',**FIXED)
    t=np.array(e['counts'])
    np.testing.assert_allclose(t[:,:4],np.asarray(d['measure'])[:,:4],rtol=1.e-11,atol=1.e-10)
    assert t[:,0].sum()==e['n']==d['detail']['reference'] and 0<e['distinct']<=e['n']
    for name in NAMES:
        z=e['diagnostics'][name]
        assert all(isfinite(z[k]) and z[k]>0 for k in ('mass','max_ratio','observed_max','inverse_max','effective'))
        assert z['observed_max']<=z['max_ratio'] and z['effective']<=e['n']+1.e-6
    match(analyze(t),e['stats'])
    ten=family(a['stats'],24,7629125,[(k,) for k in ten_names])
    paired=family(b['stats']['paired'],12,8025124,
                  [(j,k) for j in ('ten','slot') for k in ('deciles','uniform','original')])
    direct=family(b['stats']['direct'],32,8025125,[(k,) for k in DIRECT])
    shift=family(e['stats'],8,8025128,[(j,k) for j in NAMES[2:] for k in NAMES[:2]])
    head=evidence(folder/'refitLog76.json',b['refit'])['head']
    assert head==d['model'] and b['refit']==d['refit'] and b['policy']==d['training'][0]
    choice=choose(ten,paired,direct,shift)
    tag=choice['selected']
    assert all(digest(folder/f)==pin for f,pin in files.items())
    return dict(**choice,files=files,law=FIXED.get(tag),array=PINS.get(tag),split_limit=40,age_floor=8,
                original=a['original'],fit=head,start=b['policy'],plan=digest(folder/'FIXED_SPLIT_CN.md'))


if __name__=='__main__':
    import json,sys
    from pathlib import Path
    print(json.dumps(validate(Path(sys.argv[1])),indent=1,allow_nan=False))
