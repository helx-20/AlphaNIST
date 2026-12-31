"""Re-use both sealed 86-88k data samplers. Swap only the starting checkpoint bundle."""
from hashlib import sha256
from pathlib import Path
import sys,json,re
from dense_build import HERE,edit,write
from seven_build import pinned
from pick_parent import validate,phase

PARENTS={'phasewr':'wpick','phaserw':'mixed'}
RULES={'phasewr':'mixed','phaserw':'wpick'}
RELEASE={'pick88mixedv2':'03a0a9c8e6676664717622d45c34a9016f9b35d1dd9950527600425dcce2df0f',
         'pick88wpickv1':'bfaeb31678805c645f2da4f6ffdc14798b24d3022eb1f0680618f39738699cbc'}
PLAN='1e1dff8fbc5bff915f8b7ce244f07f9b92f336c9e7eff888101f22a98d473148'


def original(m):
    assert m in ('wpick','mixed')
    name='pick88'+m+('v1' if m=='wpick' else 'v2')
    audit='audit'+name+'r1'
    raw=Path(name+'.sha').read_bytes()
    assert sha256(raw).hexdigest()==RELEASE[name]
    index={name:{},audit:{}}
    for line in raw.decode().splitlines():
        expected,f=line.split()
        body=Path(f).read_bytes()
        assert sha256(body).hexdigest()==expected
        if '/' in f:
            d,k=f.split('/',1)
            assert k not in index[d]
            index[d][k]=body
    rev=Path(name+'.commit').read_text().strip()
    t=index[name]
    assert t['reach.json']==(HERE/f'pickLong118{m}86.json').read_bytes()
    meta=json.loads(t['reach.json'])
    assert meta['dataset']==m and validate(meta)==phase(86)
    return t,index[audit],rev


def derive(tag,k,rev):
    assert tag in RULES and type(k)is int and k==86 and re.fullmatch('[a-f0-9]{40}',rev)
    parent,rule=PARENTS[tag],RULES[tag]
    train,proof,old=original(rule)
    other,_,_=original(parent)
    initial,before=dict(train),dict(proof)
    edit(train,'more_plan.py',(sha256(train['reach.json']).hexdigest(),sha256(other['reach.json']).hexdigest()))
    train['reach.json']=other['reach.json']
    edit(train,'search_trial.py',("family='"+rule.capitalize()+"'","family='"+tag.capitalize()+"'"))
    mod='packet' if rule=='mixed' else 'wpick'
    state,transfer,review=[mod+'_'+f+'.py' for f in ('state','transfer','review')]
    edit(proof,state,(old,rev),("METHODS={'"+rule+"':","METHODS={'"+tag+"':"))
    edit(proof,review,("tag=='"+rule+"'","tag=='"+tag+"'"))
    edit(proof,transfer,("'pick88'","'phase88'"))
    assert {n for n in initial if initial[n]!=train[n]}=={'search_trial.py','more_plan.py','reach.json'}
    assert {n for n in before if before[n]!=proof[n]}=={state,review,transfer}
    return train,proof


def eligible(rev):
    from short_build import winner
    for name in ('piece_note.py','short_build.py','SHORT_TRAIN_CN.md','PICK_PHASE_CN.md',
                 'pick_phase_build.py','test_pick_phase_build.py','pick_parent.py','seven_build.py','dense_build.py'):
        pinned(name,rev)
    assert sha256(pinned('PICK_PHASE_CN.md',rev)).hexdigest()==PLAN
    for m in PARENTS.values():
        entry=json.loads(pinned(f'pickLong118{m}86.json',rev))
        for n,key in ((36,'pilot'),(2000,'audit')):
            assert sha256(pinned(m.capitalize()+f'GrowplainS80U{n}.json',rev)).hexdigest()==entry[key]
    d,b=[json.loads(pinned(f,rev)) for f in ('pieceResults118.json','pieceSignal118.json')]
    g=sha256(pinned('pieceGram118formal.json',rev)).hexdigest()
    assert g==d['source']==b['gram'] and winner(d,b) is None
    return g


def build(tag,k,rev,op):
    assert tag in RULES and int(k)==86 and op in ('create','check')
    frozen=eligible(rev)
    train,proof=derive(tag,int(k),rev)
    name=f'pick88{tag}v1'
    return dict(tag=tag,base=86,rev=rev,origin=RELEASE,frozen=frozen,parent=PARENTS[tag],second=RULES[tag],
                train=write(Path(name),train,op=='create'),audit=write(Path('audit'+name+'r1'),proof,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
