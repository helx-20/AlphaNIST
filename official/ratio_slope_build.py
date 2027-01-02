"""Add only a read-only counter to the sealed single-round replay."""
from pathlib import Path
from clean_high import sealed
import sys

PARENT='51d2c4e074c5ee51301049d80cefe74b5773bfea40e2463b37c1295e39deeb91'


def one(s,a,b):
    assert s.count(a)==1
    return s.replace(a,b)


def build(path,dest):
    d=sealed(path/'normRound143v1','list.sha',PARENT)
    s=d['norm_draw.py']
    a='    if monitor is not None:\n        active='
    s=one(s,a,'''    if hasattr(monitor,'close'):
        monitor.append(action,mu.detach(),std,old,sign,ratio,z,inactive,
                       -mult[:,0]*(z[:,3].square()-1.),clip,
                       ((param>=lo)&(param<=hi)).double())
    elif monitor is not None:
        active=''')
    d['norm_draw.py']=s
    s=d['norm_round_draw.py']
    s=one(s,'        def update(j):','''        from ratio_slope import Counter
        if self.kind=='n':
            self.counter=Counter(params,self.w)
        def update(j):''')
    s=one(s,'            return scores(self.alg,flat,self.w)','''            out=scores(self.alg,flat,self.w,monitor=self.counter)
            self.counter.close()
            return out''')
    d['norm_round_draw.py']=s
    s=d['clean_shadow.py']
    s=one(s,'                    xs.append(x.cpu())',"""                    if method.startswith('n'):
                        r['methods'][method]['slope']=draw.counter.dump()
                    xs.append(x.cpu())""")
    d['clean_shadow.py']=s
    for name,code in d.items():
        compile(code,name,'exec')
        with (dest/name).open('x') as f:
            f.write(code)
    print('ADDED_SLOPE',PARENT[:10],len(d))


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
