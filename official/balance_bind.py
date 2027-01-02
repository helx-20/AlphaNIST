"""Prepare a new immutable 0.4 overlay. Input is a verified norm_bind.py output."""
from hashlib import sha256
from pathlib import Path
import argparse

from norm_bind import VERSIONS as PARENT
VERSIONS={
    "ffjz":["ffhb",0,1000,"6b0ce8b0a29b432618a2acefc0e6b1bb59f93ccae45b9ffb1b80be26d86403df"],
    "fcjz":["fcha",0,1000,"4ccbd09c318fc06f7accbbe737010673476699a4b8610b6a01c0891f86c9cae5"],
    "fnhz":["fnhb",0,1000,"9a1e463dce80f95683927ccc1121b6d233409c74bc7ae9aa7aa6955062fd4dd1"],
    "ffjd":["ffhb",0.0024,7000,"411fa31cccc487551542e37ebedd6191af9d4193919190d2576efbac8537b267"],
    "fcjd":["fcha",0.0024,7000,"1558b415772e4de9cd10c8a98b8fd47c53189af58064821c2b3dc95b3b4e8150"],
    "fnhd":["fnhb",0.0024,7000,"f4885cee36e32308fb4511f6defd288ce829f004b9a8e20f0afa55eede95eb5e"],
}


def digest(b):return sha256(b).hexdigest()


def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)


def build(src,before,v,out):
    base,beta,limit,expected=VERSIONS[v]

    b=str(float(beta))
    seal=before/'version.sha'
    assert digest(seal.read_bytes())==PARENT[base]
    for line in seal.read_text().splitlines():
        h,f=line.split()
        assert '..' not in f and not f.startswith('/') and h==digest((before/f).read_bytes())
    files={p.name:p.read_text() for p in (before/'core').iterdir() if p.is_file()}
    s=files['clean_ancestor.py']
    s=once(s,f"CLEAN_VERSION']=='{base}'",
           f"CLEAN_VERSION']=='{v}'")
    files['clean_ancestor.py']=s
    s=files['search_trial.py']
    s=once(s,"return .006 if self.name in ('reference','repeat','growplain','growtree') else 0.",
           f"assert self.name=='growplain'\n        return {b}")
    s=once(s,"self.updates in (8,7000)",
           f"self.updates in (8,{limit})")
    files['search_trial.py']=s
    s=files['pool_schedule.py']
    s=once(s,"Restore the five-task 84k state and switch entropy inside a continuous run.",
           "Continue from 113k with an explicit entropy coefficient and unmodified trainable scales.")
    s=once(s,"return .006 if step<=OPEN[updates] else 0.",
           f"return {b}")
    s=once(s,"trial.entropy==.006",
           f"trial.entropy=={b}")
    files['pool_schedule.py']=s
    s=files['commit_guard.py']
    s=once(s,"stats=torch.stack(draws.ledger).cpu()",
           "stats=torch.stack(draws.ledger).cpu(),\n                            balance=torch.stack(draws.balanced).cpu(),coef=alg.entropy_coef")
    files['commit_guard.py']=s
    s=files['norm_draw.py']
    s=once(s,"    assert s.training_type",
           f"    assert drawer.alg.entropy_coef=={b}\n    assert s.training_type")
    s=once(s,"def block(actor,obs,action,adv,old,entropy,clip):",
           "def block(actor,obs,action,adv,old,entropy,clip,monitor=None):")
    s=once(s,"    grads=torch.autograd.grad(mu",
           "    if monitor is not None:\n        active=((param>=lo)&(param<=hi)).double()\n        monitor.append(((-mult*(z.square()-1.)).detach()*active,active,\n                        param.detach().clone(),std.detach().clone()))\n    grads=torch.autograd.grad(mu")
    s=once(s,"def scores(alg,flat,w,chunk=16384):",
           "def scores(alg,flat,w,chunk=16384,monitor=None):")
    s=once(s,"alg.entropy_coef,alg.clip_param))",
           "alg.entropy_coef,alg.clip_param,monitor))")
    s=once(s,"        drawer.ledger=[]",
           "        drawer.ledger=[]\n        drawer.balanced=[]")
    s=once(s,"    for j in range(20):",
           "    e=[]\n    for j in range(20):")
    s=once(s,"            norm=scores(drawer.alg,flat,w)",
           "            monitor=[]\n            norm=scores(drawer.alg,flat,w,monitor=monitor)")
    s=once(s,"        drawn.append(idx);used.append(bw)",
           "        e.append(dlogs(monitor,w,idx,bw))\n        drawn.append(idx);used.append(bw)")
    s=once(s,"    drawer.ledger.append(record)",
           "    drawer.balanced.append(summary_log(e))\n    drawer.ledger.append(record)")
    s=s.rstrip()+'\n'+"\n\ndef dlogs(parts,w,idx,bw):\n    # Before averaging across workers, global norm clipping and Adam.\n    policy=torch.cat([v[0] for v in parts])\n    active,raw,std=parts[0][1:]\n    actual=bw.double()\n    return torch.stack(((policy*w[:,None]).mean(0),active*w.mean(),\n                       (policy[idx]*actual[:,None]).mean(0),active*actual.mean(),\n                       raw.double(),std.double(),active.double()))\n\n\ndef summary_log(events):\n    z=torch.stack(events)\n    torch._assert_async(torch.isfinite(z).all(),'nonfinite scale evidence')\n    return z"+'\n'
    files['norm_draw.py']=s
    s=files['test_norm_draw.py']
    s=once(s,"        actual=block(actor,obs,x,advantage,before,.006,.2)",
           "        monitor=[]\n        actual=block(actor,obs,x,advantage,before,.006,.2,monitor)\n        from norm_draw import dlogs\n        choose=torch.tensor([1,5,5,9,2,8])\n        paid=torch.tensor([.3,2.,2.,1.1,.7,.6])\n        c=dlogs(monitor,w,choose,paid)\n        assert c.shape==(7,8) and torch.isfinite(c).all()\n        p=actor.distribution.std_param\n        for i,(batch,weights) in enumerate(((loss,w),(loss[choose],paid.double()))):\n            dy,=torch.autograd.grad((batch*weights).mean(),p,retain_graph=True)\n            torch.testing.assert_close(c[2*i]-.006*c[2*i+1],(dy*p).double(),atol=2e-5,rtol=2e-5)")
    s=s.replace('.006',b).replace('PASS norm143','PASS norm143 beta='+b+' full and paid log scale')
    files['test_norm_draw.py']=s
    assert all('.006' not in files[n+'.py'] for n in ('norm_draw','test_norm_draw','pool_schedule','search_trial'))
    for name,body in files.items():
        if name.endswith('.py'):compile(body,name,'exec')
    manifest=''.join(digest(files[p].encode())+'  core/'+p+'\n' for p in sorted(files))
    assert digest(manifest.encode())==expected,(v,digest(manifest.encode()))
    if out is not None:
        out.mkdir(exist_ok=False)
        (out/'core').mkdir()
        for name,body in files.items():(out/'core'/name).write_text(body)
        (out/'version.sha').write_text(manifest)
    print(v,expected)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('v',choices=VERSIONS)
    parser.add_argument('--out',type=Path)
    build(Path(__file__).parent,**vars(parser.parse_args()))
