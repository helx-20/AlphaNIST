"""Re-use the sealed runner's data collection and replay. Branch only at one frozen rollout."""
from pathlib import Path
from clean_high import sealed
import sys

ORIG='9494d3a90891b043ad9b3838e35c91e25fde69fc05e0ae9cfef1b467db5b1e60'
L2='f4885cee36e32308fb4511f6defd288ce829f004b9a8e20f0afa55eede95eb5e'
BASE='28036e54cc0870effdc0652ecab89c4c865d5c8a201e0f4e153f73e062dda214'


def build(w,p):
    source=sealed(w/'rankedReplay97v2','list.sha',ORIG)
    norm=sealed(w/'clean130fnhd','version.sha',L2)
    sealed(w/'clean130bn','version.sha',BASE)
    entry=source['clean_entry.py'].replace('RankedReplay','NormRound')
    entry=entry.replace('from ranked_hook import activate\\n    activate()\\n    ','')
    assert 'ranked_hook' not in entry
    sample=source['clean_sample.py'].replace('four independent pools','one independent pool')
    sample=sample.replace('BATCHES=192','BATCHES=48').replace("4 if part=='pilot'", "1 if part=='pilot'")
    sample=sample.replace("(1200 if part=='pilot' else 1300)", "(1600 if part=='pilot' else 1700)")
    sample=sample.replace('    validate(alg)', '''    validate(alg)
    from noise_law import install
    install(alg,dist.get_rank()+96)''')
    sample=sample.replace('assert (x is None)==(i%4!=3)','assert x is not None').replace('i%4==3 and rank==0','rank==0')
    sample=sample.replace('    from ranked_hook import HOLD\n    assert not HOLD\n','')
    assert 'ranked_' not in sample
    shadow=source['clean_shadow.py'].replace('from ranked_draw import ARMS','from norm_round_draw import ARMS,Draw,BETA')
    shadow=shadow.replace('from ranked_hook import draw as from_rollout,batches as generator\n','')
    shadow=shadow.replace('75300000','82300000')
    shadow=shadow.replace('def step(alg,ids,w):','def step(alg,draw):')
    shadow=shadow.replace('from ranked_gauge import Gauge','from norm_round_gauge import Gauge')
    shadow=shadow.replace('Gauge(alg,ids,w)','Gauge(alg,draw)').replace('generator(st,ids,w)','draw.batches')
    shadow=shadow[:shadow.index('                book,frozen=')]+'''                r=dict(repetition=rep,seed=seed,methods={})
                xs=[]
                for method in ARMS:
                    restore(alg,start)
                    distn._distribution=saved
                    alg.entropy_coef=BETA[method[1]]
                    draw=Draw(alg,mass,method,seed)
                    torch.cuda.manual_seed(seed+7)
                    grad,rates,trace=step(alg,draw)
                    delta=params(alg.actor)-initial
                    assert grad.shape==delta.shape and delta.norm()>0 and torch.isfinite(delta).all()
                    x=torch.stack((grad,delta))
                    r['methods'][method]=dict(rates=rates,gauge=trace,**draw.read(),
                        vector=fingerprint([x]),norm=fingerprint([*alg.actor.buffers(),*alg.critic.buffers()]))
                    xs.append(x.cpu())
                methods=r['methods']
                assert len({x['norm'] for x in methods.values()})==1
                assert len({methods[a]['selection'] for a in methods})==5
                for kind in ('p','u'):
                    assert len({methods[kind+b]['selection'] for b in BETA})==1
                seed_keys.append(methods['pz']['selection'])
                values.append(torch.stack(xs))
                record.append(r)
                del draw
        finally:
            alg.entropy_coef=.006
''' +shadow[shadow.index('            restore(alg,start)\n            distn._distribution=saved\n    equal(rng'):]
    shadow=shadow.replace('assert all(x[\'methods\'][\'same\'][\'selection\']!=x[\'methods\'][\'single\'][\'selection\'] for x in record)','assert alg.entropy_coef==.006')
    assert 'ranked_' not in shadow and 'book[' not in shadow and 'generator(st' not in shadow
    d={'clean_entry.py':entry,'clean_sample.py':sample,'clean_shadow.py':shadow,
       'noise_law.py':norm['core/noise_law.py'],'norm_draw.py':norm['core/norm_draw.py']}
    for name,s in d.items():
        compile(s,name,'exec')
        with (p/name).open('x') as f:f.write(s)
    env={'__name__':'test'}
    exec(entry,env)
    env['build'](w/'clean130bn/core/train.py')
    print('NORMS_BUILT',len(d),L2[:10])


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
