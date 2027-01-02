"""Use the frozen W113 policy to draw four independent 32-step candidate windows per block."""
from pathlib import Path
from clean_high import sealed
import sys

SOURCE='71ed7590d39d66e33c64bb4f0eefa1992a1dfe04a8ba070fd9f701d254e00061'
BASE='28036e54cc0870effdc0652ecab89c4c865d5c8a201e0f4e153f73e062dda214'


def change(x,a,b,count=1):
    assert x.count(a)==count,a
    return x.replace(a,b)


def build(w,p):
    source=sealed(w/'normRound143v3','list.sha',SOURCE)
    sealed(w/'clean130bn','version.sha',BASE)
    entry=change(source['clean_entry.py'],'NormRound','WideRound',2)
    sample=source['clean_sample.py'].replace('one independent pool','four independent pools')
    sample=change(sample,'BATCHES=48','BATCHES=192')
    sample=change(sample,"1 if part=='pilot'", "4 if part=='pilot'",2)
    sample=change(sample,"(1600 if part=='pilot' else 1700)", "(1900 if part=='pilot' else 2000)")
    sample=change(sample,'assert x is not None\n            if rank==0:',
                  'assert (x is None)==(i%4!=3)\n            if i%4==3 and rank==0:')
    sample=change(sample,'    dist.barrier()\n    print(\'SHADOW_END\'',
                  '    from norm_round_draw import HOLD\n    assert not HOLD\n    dist.barrier()\n    print(\'SHADOW_END\'')
    shadow=change(source['clean_shadow.py'],'from norm_round_draw import ARMS,Draw,BETA',
                  'from norm_round_draw import ARMS,Draw,BETA,HOLD,view,key')
    shadow=change(shadow,'82300000+','83500000+')
    shadow=change(shadow,'    start=copy.deepcopy(snapshot(alg))','''    assert (mass==1.).all() and serial%2==0 and len(HOLD)==(serial//2)%4
    HOLD.append(view(st,True))
    source=key(HOLD[-1])
    if len(HOLD)<4:
        return None,dict(serial=serial,data=storage_key(st),mass=fingerprint([mass]),source=source)
    kept=[key(x) for x in HOLD]
    assert len(set(kept))==4
    start=copy.deepcopy(snapshot(alg))''')
    shadow=change(shadow,"                    if method.startswith('n'):\n                        r['methods'][method]['slope']=draw.counter.dump()\n",'')
    shadow=change(shadow,"""                assert len({methods[a]['selection'] for a in methods})==5
                for kind in ('p','u'):
                    assert len({methods[kind+b]['selection'] for b in BETA})==1""",
                  "                assert len({methods[a]['selection'] for a in methods})==4")
    shadow=change(shadow,'    return y,dict(serial=serial,data=before,','''    assert kept==[key(x) for x in HOLD]
    HOLD.clear()
    return y,dict(serial=serial,source=source,kept=kept,data=before,''')
    shadow=change(shadow,'        for m in ARMS:\n            for k in',"""        for m in ARMS:
            u=record[0]['methods'][m]
            v=record[2]['methods'][m]
            print('WIDE_REPEAT',rank,m,[(h,u[h]==v[h]) for h in ('first','index_sha','weight_sha','rates','norm','vector')],flush=True)
        for m in ARMS:
            for k in""")
    sample=change(sample,'        rec=sample(runner,target,law,dest,part,i)',"""        rec=sample(runner,target,law,dest,part,i)
        if i%4==3:
            # Return transient tensors to the driver before Warp launches the next simulation.
            import gc
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            free,total=torch.cuda.mem_get_info()
            print('WIDE_RELEASE',rank,i,free//2**20,torch.cuda.memory_reserved()//2**20,flush=True)
            assert free>=3*1024**3""")
    d={'clean_entry.py':entry,'clean_sample.py':sample,'clean_shadow.py':shadow,
       'noise_law.py':source['noise_law.py'],'norm_draw.py':source['norm_draw.py']}
    for name,s in d.items():
        compile(s,name,'exec')
        with (p/name).open('x') as f:f.write(s)
    env={'__name__':'test'}
    exec(entry,env)
    env['build'](w/'clean130bn/core/train.py')
    print('WIDE_BUILT',len(d),SOURCE[:10])


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
