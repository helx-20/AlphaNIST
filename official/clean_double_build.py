"""Build the two-pool replay from frozen eight-way sources. Leave both trainers untouched."""
from pathlib import Path
import hashlib
import sys

SOURCE='361608cda683b861cbd345e30a04524a04e31a1ea4e6279e7df08143dd85f5f3'


def files(path):
    raw=(path/'list.sha').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SOURCE
    out={}
    for line in raw.decode().splitlines():
        h,k=line.split()
        assert k.endswith('.py') and Path(k).name==k and k not in out
        s=(path/k).read_bytes()
        assert hashlib.sha256(s).hexdigest()==h
        out[k]=s.decode()
    return out


def generate(path):
    base=files(path)
    names=['clean_entry.py','clean_shadow.py','clean_sample.py','global_quota.py','prefix_order.py']
    d={k:base[k] for k in names}
    for k in ('clean_double_select.py','clean_double_hook.py'):
        d[k]=Path(__file__).with_name(k).read_text()
    def edit(k,old,new,n=1):
        assert d[k].count(old)==n,(k,old,d[k].count(old))
        d[k]=d[k].replace(old,new)
    edit('clean_entry.py','from prefix_shadow import activate','from clean_double_hook import activate')
    edit('clean_shadow.py','from clean_schedule import ARMS,from_rollout,generator',
         'from clean_double_select import ARMS\nfrom clean_double_hook import draw as from_rollout,batches as generator')
    s='clean_sample.py'
    edit(s,'two 32-step windows of each independently reset 96-step pool','two independent pools, comparing the last 32 steps')
    edit(s,'BATCHES=24','BATCHES=48')
    edit(s,'WINDOWS=(0,64)','WINDOWS=(64,)')
    edit(s,"arm in ('base','both')","arm=='base'",2)
    edit(s,"1 if part=='pilot' else BATCHES","2 if part=='pilot' else BATCHES",2)
    edit(s,"(100 if part=='pilot' else 500)+(100 if arm=='both' else 0)+i","(800 if part=='pilot' else 900)+i")
    edit(s,'            if rank==0:',"            assert (x is None)==(i%2==0)\n            if i%2==1 and rank==0:")
    edit(s,'    dist.barrier()', '    from clean_double_hook import HOLD\n    assert not HOLD\n    dist.barrier()')
    # In the source, 'same' and reshuffle have the same first batch. Here 'single'
    # has distinct probabilities and weights. Compare identical selections instead.
    edit('clean_shadow.py',"    diff=y[:,0,0].double()-y[:,1,0].double()\n    assert (diff.norm(dim=-1)/y[:,0,0].double().norm(dim=-1)).amax()<1.e-5",
         "    assert all(x['methods']['same']['selection']!=x['methods']['single']['selection'] for x in record)")
    edit('clean_shadow.py','                values.append(torch.stack(xs))',"""                assert not torch.equal(book['same'][0][0],book['single'][0][0])
                restore(alg,start)
                distn._distribution=saved
                torch.cuda.manual_seed(seed+7)
                repeated,again=step(alg,*book['same'])
                ref_first=xs[0][0].double()
                err=float((repeated.cpu().double()-ref_first).norm()/ref_first.norm())
                assert err<1.e-5 and again==r['methods']['same']['rates'],err
                r['matched_error']=err
                values.append(torch.stack(xs))""")
    return d


def write(path,target):
    target.mkdir()
    docs=generate(path)
    rows=[]
    for name in sorted(docs):
        text=docs[name]
        compile(text,name,'exec')
        with (target/name).open('xb') as f:f.write(text.encode())
        rows.append(hashlib.sha256(text.encode()).hexdigest()+'  '+name)
    raw=('\n'.join(rows)+'\n').encode()
    with (target/'list.sha').open('xb') as f:f.write(raw)
    print('DOUBLE',hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    write(Path(sys.argv[1]),Path(sys.argv[2]))
