"""The new table changes input and action, not the initial Gaussian stream."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from wide_initial import DATASET,DIGEST,ACTOR,TAGS,checked,trials,PREVIOUS


def run(home):
    with TemporaryDirectory() as d:
        root=Path(d)
        for name in PREVIOUS:
            f=name+'GrowplainS80U4000.json'
            (root/f).write_bytes((home/f).read_bytes())
        pins=trials(root,'widebag',36)
        assert set(pins)=={80,81}
        for arm in TAGS:
            ref=trials(root,arm,36)
            test=arm=='wideback'
            for s,(b,a,x) in ref.items():
                assert (x is not None)==test
                assert (b,a)==pins[s][:2]
            name=arm.capitalize()+'GrowplainS80U36'
            q=dict(stem=name,initial=['first','second'],entropy_on=36,entropy_off=0,parent=ACTOR,
                   solver_faults=0,reference=dict(dataset=DATASET,copies=DIGEST),actions=[])
            if test:
                q['reference']['recovery']=arm
            for s,(b,a,_) in pins.items():
                q['actions'].append(dict(seed=s,before=[b],after=[a],actions=[f'different-{s}']))
            f=root/(name+'.json')
            f.write_text(json.dumps(q))
            for s,(b,a,x) in trials(root,arm,4000).items():
                assert x==f'different-{s}'
                for i in range(4):
                    logs=[]
                    emit=checked(lambda *args: logs.append(args),{s:(b,a,x)})
                    v=[b,a,x]
                    if i:
                        v[i-1]='other'
                    for j in range(32):
                        emit('GROW_ACTION',s,j,*v)
                    try:
                        emit('GROW_BEFORE_UPDATE',s,'now')
                    except RuntimeError:
                        assert i and logs[-1][0]=='RESTART_INITIAL_MISMATCH'
                    else:
                        assert not i and logs[-1][0]=='RESTART_INITIAL_OK'
            q['reference']['copies']='invalid'
            f.write_text(json.dumps(q))
            try:
                trials(root,arm,4000)
            except AssertionError:
                pass
            else:
                raise AssertionError('data binding')
            q['reference']['copies']=DIGEST
            f.write_text(json.dumps(q))
    print('V, VR startup, RNG, action mismatches and table binding OK')


if __name__=='__main__':
    run(Path(__file__).resolve().parent)
