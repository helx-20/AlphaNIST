"""Reuse the immutable 112-116k adaptive training tree, adjusting only which states can be restored."""
import ast,json,re,sys
from hashlib import sha256
from pathlib import Path
from dense_build import edit,write,HERE
from seven_build import pinned

ORIGINAL='road116stepwisev1'
STAMP='c11a628c896b5e7f0cd9e4e8a8ad88817049a3233e13f70ab5a9b8a7e98387ac'
PREVIOUS='1730970b62edb48827704a300a5a1e4c3fb02fdd'
PARENT='8f2d685a75b8c729689866c34d87da70f8aabef94294789108eb2cc8df5e8e24'
RUN='18a613e88ef30c10cf5428cf4e5bef66ea2a70a78e5c683530a87e1b9918daeb'
NOTE='93f2254b7e18d8cf8fac4daf209526ffb4a2843b075964cc16ab05b9dbb77c9f'
ARMS={'oneback':(1,2,4,8),'wideback':(1,2,4,8,16)}


def digest(b):
    return sha256(b).hexdigest()


def original():
    raw=Path(ORIGINAL+'.sha').read_bytes()
    assert digest(raw)==STAMP
    tr,pr={},{}
    for line in raw.decode().splitlines():
        h,f=line.split()
        body=Path(f).read_bytes()
        assert digest(body)==h
        if f.startswith(ORIGINAL+'/'):
            tr[f.split('/',1)[1]]=body
        elif f.startswith('audit'+ORIGINAL+'r1/'):
            pr[f.split('/',1)[1]]=body
        elif f==ORIGINAL+'.commit':assert body.decode().strip()==PREVIOUS
        else:assert f==ORIGINAL+'.json'
    assert digest(tr['reach.json'])==PARENT
    return tr,pr


def archive(data,levels):
    # Eligibility remains n>8 even when 16 may be stored. The ring and its clock are separate.
    table=[levels.index(i) if i in levels else -1 for i in range(levels[-1]+1)]
    changes=[
        ('self.moves=torch.zeros((3,2,2)',f'self.ord=torch.tensor({table},device=device)\n        self.moves=torch.zeros(({len(levels)},2,2)'),
        ('self.lead[s]=torch.where(failed,(prev*2).clamp_max(8),(prev//2).clamp_min(2))',
         f"ceiling=torch.where(self.clock[s]>16,{levels[-1]},8)\n"
         "            self.lead[s]=torch.where(failed,torch.minimum(prev*2,ceiling),(prev//2).clamp_min(1))"),
        ('ix=(self.chosen[lane]//4).long()',"""ix=self.ord[self.chosen[lane]]
        torch._assert_async((ix>=0).all(),'unknown edge lead')""")]
    edit(data,'clock_index.py',*changes)
    edit(data,'clock_state.py',
        ('of 2, 4 or 8.',f'of {levels}.'),
        ('from clock_index import Index,BACK',f'from clock_index import Index\nBACK={levels[-1]}'),
        ('self.levels=(2,4,8)',f'self.levels={levels}'),
        ('CAPACITY,3,self.width',f'CAPACITY,{len(levels)},self.width'),
        ('val=self.cache[ptr,lead[k]//4]',"""order=self.bank.ord[lead[k]]
        torch._assert_async((order>=0).all(),'unavailable clock')
        val=self.cache[ptr,order]"""),
        ('            src=self.ring[(t-lead)%BACK,keep]',"""            if lead==16:
                # Never copy a frame from before the start. Such a slot is capped at eight.
                use=age[keep]>=16
                self.cache[where[~use],j]=self.cache[where[~use],j-1]
                ids=keep[use]
                src=self.ring[(t-lead)%BACK,ids]
                torch._assert_async(((src[:,72]==slot[ids])&(src[:,73]==age[ids]+1-lead)).all(),
                                    'distant source crossed terminal boundary')
                self.cache[where[use],j]=src
                continue
            src=self.ring[(t-lead)%BACK,keep]"""))


def estimator(proof,levels):
    # Independent replay uses sorted positions. The training implementation uses integer doubling.
    size=len(levels)
    edit(proof,'clock_check.py',
         ('self.level=np.full(len(tasks),4,dtype=int)',f'self.level=np.full(len(tasks),4,dtype=int)\n        self.options=np.asarray({levels})'),
         ('self.moves=np.zeros((3,2,2)',f'self.moves=np.zeros(({size},2,2)'),
         ('self.bylead=np.zeros((3,5)',f'self.bylead=np.zeros(({size},5)'),
         ('self.episodes=np.zeros((3,3)',f'self.episodes=np.zeros(({size},3)'),
         ('self.chosen[reused]//4','self.options.searchsorted(self.chosen[reused])'),
         ('idx=self.chosen[outgoing]//4','idx=self.options.searchsorted(self.chosen[outgoing])'),
         ('self.chosen[outgoing],[2,4,8]','self.chosen[outgoing],self.options'),
         ('self.level[current]=np.take([2,4,8],np.clip(idx[ok]+np.where(label[u]>0,1,-1),0,2))',
          """next_index=idx[ok]+np.where(label[u]>0,1,-1)
            # height is the original failure step minus eight.
            hi=self.options.searchsorted(self.height[current]+8,side='left')-1
            assert (hi>=3).all()
            self.level[current]=self.options[np.clip(next_index,0,hi)]"""),
         ('lead[lead>0]//4','self.options.searchsorted(lead[lead>0])'),
         ('self.chosen[self.offset>0]//4,minlength=3',f'self.options.searchsorted(self.chosen[self.offset>0]),minlength={size}'),
         ('self.level,[2,4,8]','self.level,self.options'),
         ('self.bylead[[0,2]]','self.bylead[self.options!=4]'),
         ('return dict(adaptive=self.adapt,assigned=',"return dict(levels=self.options.tolist(),adaptive=self.adapt,assigned="))


def vary(tag,rev,baseline,guard):
    tr,pr=original()
    new=dict(tr)
    check=dict(pr)
    levels=ARMS[tag]
    archive(new,levels)
    estimator(check,levels)
    edit(new,'search_trial.py',("else 'Stepwise'","else '"+tag.capitalize()+"'"))
    assert digest(baseline)==RUN
    ref=json.loads(baseline)
    assert ref['code']==PREVIOUS and ref['parent']==ref['start']==json.loads(tr['reach.json'])['actor'] and ref['age']==116000
    assert ref['stem']=='StepwiseGrowplainS94U4000' and ref['reference']['recovery']=='stepwise'
    assert [x['seed'] for x in ref['actions']]==[94,95]
    records=[dict(seed=r['seed'],before=r['before'],after=r['after'],first=r['actions'][0]) for r in ref['actions']]
    new['edge_draws.json']=json.dumps(dict(arm=tag,reference=records),sort_keys=True).encode()
    new['edge_initial.py']=guard
    ast.parse(guard)
    edit(check,'more_audit.py',("recovery='stepwise'","recovery='"+tag+"'"))
    edit(check,'more_state.py',(PREVIOUS,rev),('Stepwise{name.capitalize()}',tag.capitalize()+'{name.capitalize()}'))
    edit(check,'more_transfer.py',("'road116stepwise'","'road116"+tag+"'"))
    assert {f for f in new if new[f]!=tr.get(f)}=={'clock_index.py','clock_state.py','search_trial.py',
                                                   'edge_draws.json','edge_initial.py'}
    assert {f for f in check if check[f]!=pr[f]}=={'clock_check.py','more_audit.py','more_state.py','more_transfer.py'}
    return new,check


def build(tag,k,rev,create):
    assert k==112 and tag in ARMS and re.fullmatch('[a-f0-9]{40}',rev)
    for f in ['edge_build.py','test_edge_build.py','dense_build.py','seven_build.py']:
        pinned(f,rev)
    assert digest(pinned('EDGE_PLAN_CN.md',rev))==NOTE
    assert digest(pinned('road117stepwise112.json',rev))==PARENT
    tr,pr=vary(tag,rev,pinned('StepwiseGrowplainS94U4000.json',rev),pinned('edge_initial.py',rev))
    name='road116'+tag+'v1'
    return dict(tag=tag,base=k,rev=rev,levels=ARMS[tag],origin=STAMP,
                train=write(Path(name),tr,create),audit=write(Path('audit'+name+'r1'),pr,create))


if __name__=='__main__':
    tag,k,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,int(k),rev,op=='create'),sort_keys=True,indent=2))
