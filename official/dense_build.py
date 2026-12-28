"""Derive the two datasets from the exact 84k continuation snapshot. No PPO edits."""
from hashlib import sha256
import ast,json,re,sys,subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
MAIN='reachgrowplain84v1'
AUDIT='auditreachgrowplain84v1r1'
BASE={MAIN:'87eaf0c4a1e7b9b2eec6ddf1ce3c0750c2cf71548b52ed1b2ed2542e90236b46',
      AUDIT:'c95cee1e18c60baf8dad4b5ce360992fa158600247adac133b433b673268daba'}
BAGS={'mildbag':'66af579331fe58d313fe3f46359b2b975b609f6a898fabc1222b4dde7ee259e4',
      'deepbag':'3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d'}
PIN={'dense_bag.py':'4b29ee69975aada99d653f6d4b47250a6a24e74eb7d613d52f5c423b5fc510fa',
     'dense_pick.py':'bb20fbcf5b368de0cacc2c8e6efad0f7b4f800a3cbc5ae7ce7a21fbdc11dce63',
     'DENSE_BANK_CN.md':'e1d208f9fe105f5edf0567bd04aa459a9d1983d855d8304213279b33835a1704',
     'dense97design.json':'b6d070f4e3a7122d38f3501fef2b620a248080ca1b8ae1b10b370507cdca817d'}


def sha(data):
    return sha256(data).hexdigest()


def original(name):
    content=Path(name+'.sha').read_bytes()
    assert sha(content)==BASE[name]
    out={}
    for line in content.decode().splitlines():
        h,f=line.split()
        b=Path(f).read_bytes()
        assert sha(b)==h
        if f.startswith(name+'/'):
            out[f[len(name)+1:]]=b
    return out


def edit(data,file,*changes):
    body=data[file].decode()
    for a,b in changes:
        assert body.count(a)==1,(file,a,body.count(a))
        body=body.replace(a,b)
    ast.parse(body)
    data[file]=body.encode()


def files(tag,rev):
    assert tag in BAGS and re.fullmatch('[0-9a-f]{40}',rev)
    name='dense97'+tag+'.json'
    for k,h in {**PIN,name:BAGS[tag],'dense_build.py':None}.items():
        b=(HERE/k).read_bytes()
        assert (h is None or sha(b)==h)
        assert subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+k])==b
    info=json.loads((HERE/'dense97design.json').read_bytes())['bags'][tag]
    assert info['file']==BAGS[tag] and info['tag']==tag
    data=original(MAIN)
    proof=original(AUDIT)
    before={k:sha(v) for k,v in data.items()}
    src=json.loads(data['reach.json'])
    assert info['scores']==src['scores'] and info['origin_table']==src['table']
    assert (info['actor'],info['bank'])==(src['actor'],src['bank'])
    family=tag.capitalize()
    data['starts.json']=(HERE/name).read_bytes()
    data['dense_bag.py']=(HERE/'dense_bag.py').read_bytes()
    data['dense_pin.py']=f"TAG='{tag}'\nEXPECTED='{BAGS[tag]}'\n".encode()
    for k in ('pool_draw.py','flow_draw.py'):
        edit(data,k,('from pool_catalog import WIDTH,score_table',
                     'from pool_catalog import WIDTH\nfrom dense_bag import score_table'))
    edit(data,'more_plan.py',('PARENTS={NAME:RECEIPT}',"""from dense_bag import read_bag
_BAG,_=read_bag()
assert _BAG['actor']==START and _BAG['origin_table']==TABLE
PARENTS={NAME:dict(RECEIPT,table=_BAG['table'],ratio=_BAG['ratio'])}"""))
    edit(data,'grow_source.py',('    check_law(name,p,q,(p/q).float())',
         """    from more_plan import RECEIPT
    assert fingerprint([p,q])==RECEIPT['table']
    assert fingerprint([(p/q).float()])==RECEIPT['ratio']"""))
    edit(data,'search_trial.py',("family='Extend' if self.offset else 'Search'",
         f"family='Extend' if self.offset else '{family}'"))
    changed={k for k,h in before.items() if sha(data[k])!=h}
    assert changed=={'more_plan.py','grow_source.py','search_trial.py','pool_draw.py','flow_draw.py'}
    assert set(data)-set(before)=={'dense_pin.py','dense_bag.py','starts.json'}
    edit(proof,'more_state.py',("TRAIN='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf'",f"TRAIN='{rev}'"),
         ("f'Search{name.capitalize()}", "f'"+family+"{name.capitalize()}"))
    edit(proof,'more_transfer.py',("'reach88'",f"'bag88{tag}'"))
    edit(proof,'more_audit.py',('from pool_catalog import check,score_table',
         'from pool_catalog import check\nfrom dense_bag import score_table'),
         ("    ref.update(model=entry['model']", f"    ref.update(dataset='{tag}',copies='{BAGS[tag]}',model=entry['model']"))
    edit(proof,'global_replay.py',("""    p=.2/n[tasks]
    q=.5/SIZE+.5*risk/risk.sum()""",
         """    from dense_bag import read_bag
    info,m=read_bag()
    qty=np.bincount(tasks,weights=m)
    assert np.array_equal(qty,n*(1+info['extra']))
    p=m*(.2/qty[tasks])
    q=m*(.5/m.sum()+.5*risk/(risk*m).sum())"""))
    edit(proof,'flow_proof.py',('from pool_catalog import SEEDS,WIDTH,SIZE,location,score_table',
         'from pool_catalog import SEEDS,WIDTH,SIZE,location\nfrom dense_bag import score_table,read_bag'),
         ('        assert abs(r.sum()-1)<1.e-10 and r.min()>=.5/len(tasks)',
          """        _,mult=read_bag()
        assert abs(r.sum()-1)<1.e-10 and np.all(r>=.5*mult/mult.sum())"""))
    return data,proof


def write(dest,body,create):
    if create:
        dest.mkdir()
        for f,b in body.items():
            path=dest/f
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as stream:
                stream.write(b)
    assert {str(p.relative_to(dest)):p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}==body
    return {k:sha(v) for k,v in sorted(body.items())}


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    train,audit=files(tag,rev)
    dest='bag88'+tag+'v1'
    print(json.dumps(dict(tag=tag,rev=rev,base=BASE,plan=PIN,bag=BAGS[tag],
                     train=write(Path(dest),train,op=='create'),
                     audit=write(Path('audit'+dest+'r1'),audit,op=='create')),sort_keys=True,indent=2))
