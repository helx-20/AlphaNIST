"""XA uses the sealed XR data and A restart clock. Rebuild along both paths."""
from pathlib import Path
import json,subprocess,sys
from dense_build import BASE,HERE,edit,write,sha
import boost_build as xr
import clock_build as four

PLAN='b7c7d15728819c3db0644917d9ea76abec96123daf9a77ecaaf841472077d301'
TAG='boostflex'


def combine(x,f):
    xt,xa=x
    ft,fa=f
    t,a=dict(ft),dict(fa)
    for file in ('dense_bag.py','dense_pin.py','starts.json','boost_constants.py','boost_initial.py','restart_initial.py'):
        t[file]=xt[file]
    assert sha(t['starts.json'])==xr.DIGEST
    assert json.loads(t['starts.json'])['array']==xr.BOOST
    for file in ('more_state.py','more_transfer.py','more_audit.py'):
        a[file]=xa[file]
    edit(t,'search_trial.py',("'Stepwise'","'Boostflex'"))
    edit(t,'boost_initial.py',("TAGS=('boostback',)","TAGS=('boostflex',)"),
         ("('boostback' if tag=='boostback' else None)","tag"))
    edit(a,'more_state.py',('Boostback{','Boostflex{'))
    edit(a,'more_transfer.py',("'bag88boostback'","'bag88boostflex'"))
    edit(a,'more_audit.py',("recovery='boostback'","recovery='boostflex'"))

    # Independent construction from XR. Only the clock, its audit and the name may change.
    u,b=dict(xt),dict(xa)
    for file in ('return_index.py','return_state.py'):
        del u[file]
    for file in ('clock_index.py','clock_state.py','commit_guard.py','flow_paths.py'):
        u[file]=ft[file]
    assert b'recovery=Recovery(target,True)' in u['commit_guard.py']
    edit(u,'search_trial.py',("'Boostback'","'Boostflex'"))
    u['boost_initial.py']=t['boost_initial.py']
    del b['return_check.py']
    b['clock_check.py']=fa['clock_check.py']
    b['global_replay.py']=fa['global_replay.py']
    for file in ('more_state.py','more_transfer.py','more_audit.py'):
        b[file]=fa[file]
    edit(b,'more_state.py',('Stepwise{','Boostflex{'))
    edit(b,'more_transfer.py',("'bag88stepwise'","'bag88boostflex'"))
    edit(b,'more_audit.py',("recovery='stepwise'","recovery='boostflex'"),
         ("dataset='deepbag'","dataset='boostbag'"),(xr.BAGS['deepbag'],xr.DIGEST))
    assert (u,b)==(t,a)
    return t,a


def files(tag,rev):
    assert tag==TAG
    for f in ('flex_build.py','CONTACT_ADAPT_CN.md'):
        assert subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])==(HERE/f).read_bytes()
    assert sha((HERE/'CONTACT_ADAPT_CN.md').read_bytes())==PLAN
    return combine(xr.files('boostback',rev),four.files('stepwise',rev))


def build(tag,rev,create):
    t,a=files(tag,rev)
    folder='bag88'+tag+'v1'
    return dict(tag=tag,rev=rev,base=BASE,bag=xr.DATASET,
                train=write(Path(folder),t,create),audit=write(Path('audit'+folder+'r1'),a,create))


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,rev,op=='create'),sort_keys=True))
