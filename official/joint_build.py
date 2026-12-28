"""Cross only the pinned D initial bag with the two pinned four-packet data selectors."""
from pathlib import Path
import re
import json
import sys
import subprocess

from dense_build import BASE,MAIN,HERE,BAGS,original,files,sha,edit,write
import packet_build as packet

ARMS={'dbalance':'formed','dshuffle':'mixed'}
SOURCE='eb33ac5ef99bd01fc821cacf2dedf345d587dec9'
BASE_PACKET={'formed':'ecb4c0f3a84f4fcbac5dfae37dd7b8d9f95706a5ecdda906fc0ed80f291f60a0',
             'mixed':'332411a2ee37df1190c0692d4067b7617eaa83f4811e595e5b5be4b416accdc8'}
BASE_BAG='5367a26a1cf5756b1a6656ebf17490d6f2acb2e656a1eda44a3866a84121e65f'
AUDIT='deeb8d3e6013ff45d1bd0eefce687f83bc37655e6fd1bd4b755c1c6652deebe4'
D_RECEIPT='b9f75a7ea11376fe6b8d7adc999f34c6f0e2e02df5db5485b1c08f8bf05dab15'


def verify(path,h):
    b=path.read_bytes()
    assert sha(b)==h,path
    return b


def existing(name,h):
    raw=verify(Path(name+'.sha'),h)
    for line in raw.decode().splitlines():
        expected,k=line.split()
        verify(Path(k),expected)


def merge(base,b,p,tag):
    """Compose disjoint replacements and require the same trial except for name and length."""
    src=ARMS[tag]
    assert set(base)<=set(b) and set(base)<=set(p)
    diff=lambda x:{k for k in x if base.get(k)!=x[k]}
    cd,cp=diff(b),diff(p)
    assert cd&cp=={'search_trial.py'}
    assert cd-{'search_trial.py'}=={'dense_bag.py','dense_pin.py','starts.json','more_plan.py',
                                     'grow_source.py','pool_draw.py','flow_draw.py'}
    a=dict(p)
    a.update({k:b[k] for k in cd-cp})
    edit(a,'search_trial.py',("family='"+src.capitalize()+"'","family='"+tag.capitalize()+"'"))
    check=dict(b)
    edit(check,'search_trial.py',("family='Extend' if self.offset else 'Deepbag'","family='"+tag.capitalize()+"'"),
         ('self.updates in (36,4000)','self.updates in (36,2000)'),
         ('tick!=self.trial.updates*32','tick!=self.trial.updates*128'))
    assert a['search_trial.py']==check['search_trial.py']
    assert {k for k in a if a[k]!=p.get(k)}==cd
    assert {k for k in a if a[k]!=check.get(k)}==cp-{'search_trial.py'}
    assert a['weighted_ppo.py']==base['weighted_ppo.py']
    assert sha(a['starts.json'])==BAGS['deepbag']
    return a


def proof(audit,rev):
    folder=Path('packetproof16055f6')
    raw=verify(folder/'PROOF',AUDIT)
    body={}
    for line in raw.decode().splitlines():
        h,k=line.split()
        assert Path(k).name==k
        body[k]=verify(folder/k,h)
    for k in ('global_replay.py','flow_proof.py'):
        body[k]=audit[k]
        assert body[k]==(Path('auditbag88deepbagv1r1')/k).read_bytes()
    edit(body,'packet_state.py',("METHODS={'formed':'balance','mixed':'shuffle'}",
         "METHODS={'dbalance':'balance','dshuffle':'shuffle'}"),("TRAIN='"+SOURCE+"'","TRAIN='"+rev+"'"),
         ("    header,=rows('HOST_RUN')","""    assert sorted(rows('PACKET_STREAM_OK'))==[f'PACKET_STREAM_OK {s} 32' for s in SEEDS]
    assert not rows('PACKET_STREAM_MISMATCH')
    header,=rows('HOST_RUN')"""))
    edit(body,'packet_review.py',
         ('from pool_catalog import check,score_table','from pool_catalog import check\nfrom dense_bag import score_table'),
         ("    ref.update(model=entry['model']", "    ref.update(dataset='deepbag',copies='"+BAGS['deepbag']+"',model=entry['model']"),
         ("('formed','mixed')","('dbalance','dshuffle')"),
         ("p=Path('SearchGrowplainS80U4000.json')",
          "p=Path('DeepbagGrowplainS80U4000.json')\n    assert digest(p)=='"+D_RECEIPT+"'"),
         ('vs_plain=from_base,plain=digest(p)','vs_d=from_base,deepbag=digest(p)'),
         ('pool_mixed=','pool_dshuffle='))
    # For the pilot only, use the original first segment (32 draws) for the pre-update guard.
    # Its before-update stamp is at tick 32 and is not comparable with tick 128.
    # The full run must also match its own pilot stamp at 128, before any parameter update.
    edit(body,'packet_begin.py',
         ('def checked(emit,rows):','def checked(emit,rows,short=False):'),
         ("or x!=ref[int(s)]['update']","or (not short and x!=ref[int(s)]['update'])"),
         ("""    proof=Path(sys.argv.pop(1))/'MixedGrowplainS80U36.json'
    raw=proof.read_bytes()
    assert sha256(raw).hexdigest()=='6316fda48f1f51e91a71cf1b94d0815640cf30fba59f1bb8dd2ad3ef91ba715f'
    assert os.environ['NIST_SEARCH_UPDATES']=='2000'""","""    folder=Path(sys.argv.pop(1))
    tag=sys.argv.pop(1)
    assert tag in ('dbalance','dshuffle')
    n=os.environ['NIST_SEARCH_UPDATES']
    assert n in ('36','2000')
    raw=(folder/'DeepbagGrowplainS80U4000.json').read_bytes()
    assert sha256(raw).hexdigest()=='"""+D_RECEIPT+"""'
    if n=='2000':
        pair=json.loads((folder/'JointPair86U36.json').read_bytes())
        raw=(folder/(tag.capitalize()+'GrowplainS80U36.json')).read_bytes()
        assert sha256(raw).hexdigest()==pair['receipts'][tag] and pair['deepbag']=='"""+D_RECEIPT+"""'"""),
         ("event,json.loads(raw)['actions'])","event,json.loads(raw)['actions'],n=='36')"))
    return body


def build(tag,rev,op):
    src=ARMS[tag]
    assert re.fullmatch('[0-9a-f]{40}',rev) and op in ('create','check')
    for name in ('joint_build.py','packet_build.py','BALANCE_DENSE_CN.md','test_joint_build.py'):
        assert (HERE/name).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+name])
    existing('bag88deepbagv1',BASE_BAG)
    existing('packet86'+src+'v1',BASE_PACKET[src])
    packet.pack(src,SOURCE,'check')
    b,audit=files('deepbag',rev)
    write(Path('bag88deepbagv1'),b,False)
    t=merge(original(MAIN),b,packet.derive(src),tag)
    q=proof(audit,rev)
    dest='packet86'+tag+'v1'
    return dict(tag=tag,parent=src,commit=rev,base=BASE[MAIN],bag=BAGS['deepbag'],method=packet.METHODS[src],
                files=write(Path(dest),t,op=='create'),
                proof=write(Path(dest+'proof'),q,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
