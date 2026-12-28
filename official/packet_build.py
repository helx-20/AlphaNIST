"""Derive two equal-size, data-only continuation jobs from the sealed 84k parent."""
import re
import sys
import subprocess
import json
from pathlib import Path
from dense_build import BASE,MAIN,AUDIT,original,sha,write,edit,HERE

ADD=('packet_rollout.py','balance_feature.py','balance_pool.py')
METHODS={'formed':'balance','mixed':'shuffle'}
TESTS=('packet_build.py','test_packet_rollout.py','test_balance_feature.py','BALANCE_TRAIN_CN.md','BALANCE_POOL_CN.md')
ALLOWED={'commit_guard.py','pool_runtime.py','pool_schedule.py','flow_paths.py',
         'flow_hook.py','search_trial.py','risk_coverage.py'}


def derive(tag):
    method=METHODS[tag]
    a=original(MAIN)
    before={k:sha(v) for k,v in a.items()}
    for name in ADD:
        assert name not in a
        a[name]=(HERE/name).read_bytes()
    for item in ('test_packet_rollout.py','test_balance_feature.py'):
        assert item not in a
        a[item]=(HERE/item).read_bytes()
    edit(a,'search_trial.py',('self.updates in (36,4000)','self.updates in (36,2000)'),
         ("family='Extend' if self.offset else 'Search'","family='"+tag.capitalize()+"'"),
         ('tick!=self.trial.updates*32','tick!=self.trial.updates*128'))
    edit(a,'pool_runtime.py',('trial.updates*32,6','trial.updates*128,6'))
    edit(a,'pool_schedule.py',('OPEN={36:36,4000:4000}','OPEN={36:36,2000:2000}'),
         ('ticks==32*step','ticks==128*step'),('step*32==ticks','step*128==ticks'))
    edit(a,'flow_paths.py',('for t in (512,1152)','for t in (2048,4608)'),
         ('assert n==4000','assert n==2000'),('for t in (64000,128000)','for t in (256000,)'))
    edit(a,'flow_hook.py',('self.index==2 and self.draw.at','self.index==len(self.cohorts) and self.draw.at'))
    edit(a,'risk_coverage.py',
         ('self.ticks==(len(self.steps)+1)*len(self.roots)','self.ticks==4*(len(self.steps)+1)*len(self.roots)'),
         ('rows=[len(self.steps)*n+select,','rows=[self.source_index.flatten()[select],'),
         ('ticks==self.ticks==len(self.steps)*len(self.roots)','ticks==self.ticks==4*len(self.steps)*len(self.roots)'))
    edit(a,'commit_guard.py',
         ('    alg.act=tracked_act',"""    from packet_rollout import Intake
    assert target.mode=='control' and official and cover is not None and not hasattr(reset_info,'split_net')
    packet=Intake(alg,draws,diagnostics.trial,dist.get_rank(),'"""+method+"""',target.folder)
    def with_candidates(obs):
        if ticks%128==0:
            obs=packet.collect(obs,tracked_act,guarded)
        return tracked_act(obs)
    alg.act=with_candidates"""),
         ('        if ticks==32:\n            from grow_source import random_stamp',
          """        packet.choose(ticks)
        if ticks==128:
            from grow_source import random_stamp"""),
         ('draws.finish_update(ticks,multi,primary)','draws.finish_update(ticks//4,multi,primary)'),
         ('        feedback.finish()','        packet.finish(ticks)\n        feedback.finish()'))
    assert {n for n,h in before.items() if sha(a[n])!=h}==ALLOWED
    assert sha(a['weighted_ppo.py'])==before['weighted_ppo.py']
    assert a['commit_guard.py'].count(b'update=lambda:weighted_update(alg)')==1
    assert a['commit_guard.py'].count(b'    alg.act=with_candidates')==1
    return a


def pack(tag,commit,op):
    assert tag in METHODS and re.fullmatch('[a-f0-9]{40}',commit) and op in ('create','check')
    for n in ADD+TESTS:
        f=(HERE/n).read_bytes()
        assert f==subprocess.check_output(['git','-C',str(HERE),'show',commit+':official/'+n])
    for n in ADD[1:]:
        assert (HERE/n).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show','447f0f3:official/'+n])
    body=derive(tag)
    checked=write(Path('packet86'+tag+'v1'),body,op=='create')
    return dict(tag=tag,commit=commit,base=BASE[MAIN],method=METHODS[tag],files=checked)


if __name__=='__main__':
    print(json.dumps(pack(*sys.argv[1:]),sort_keys=True,indent=2))
