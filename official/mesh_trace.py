"""Verify every lane in the same-ID counterfactual and point to the exact copy sites."""
from pathlib import Path
from hashlib import sha256
import json,sys
import torch
from mesh_check import review,STAGES
from mesh_replay import NATIVE,RIGID

PROOF='7f4c15fda3bae5185bc8f0c4cfe05639a6017bd224b1df4d5f9340ee1138554d'
BASE=Path(__file__).resolve().parent


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def check(root,source):
    rec=BASE/'mesh120pilota.json'
    assert sha(rec)==PROOF
    r=json.loads(rec.read_bytes())
    assert json.loads(json.dumps(review(root,'a',0)))==r
    model=source/'fast/.venv/lib/python3.12/site-packages/newton/_src/sim/model.py'
    robot=source/'IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/rigid_object/rigid_object.py'
    assert sha(model)==NATIVE and sha(robot)==RIGID
    for file,positions in [(model,{73:'"shape_material_mu"',167:'def _copy_variant_shape_kernel',
           183:'values[shape] = variant_values[variant_shape]',2967:'def select_body_variants',
           3046:'for launch in self._variant_copy_launches()',3074:'_SHAPE_VARIANT_ATTRIBUTES'}),
           (robot,{198:'model.select_body_variants'})]:
        lines=file.read_text().splitlines()
        for i,t in positions.items():
            assert t in lines[i-1],(i,lines[i-1])
    events=[p for p in r['events'] if any(p['change'])]
    assert len(events)==6 and [p['change'] for p in events]==[[0,2560,0,0],[2560,0,0,0],
        [1280,0,0,0],[0,1280,0,0],[0,2560,0,0],[2560,0,0,0]]
    assert [p['stack'][1][:2] for p in events]==[['assembly_variants.py',125],['assembly_variants.py',126],
        ['mesh_replay.py',62],['mesh_replay.py',62],['reset_state.py',66],['reset_state.py',66]]
    assert all(p['stack'][0]==['rigid_object.py',198,'write_mesh_variant_to_sim'] for p in events)
    assert all(p['same_id']==p['n']==1280 for p in events[2:4])
    assert not any(any(v['gap']) for v in r['events'])
    assert not any(v['solver_gap'] for v in r['states'])
    off={'refill':[2560,2560,0,0],'before_restore':[1280,1280,0,0]}
    assert all(v['gap']==off.get(v['stage'],[0,0,0,0]) for v in r['states'])
    x=torch.load(root/'case120mesh/pilota.pt',map_location='cpu',weights_only=True)
    levels={}
    for j,h in enumerate(x['history'][:2]):
        idx=h[1]['map']
        ref=h[1]['selected'].flatten()
        assert ref.shape==(2560,) and (ref!=.75).all()
        comp=[]
        for k,stage in enumerate(x['checkpoints']):
            assert stage['where']==STAGES[k]
            mask=torch.arange(2560)%2==j
            if k in (0,1,6):
                mask.fill_(True)
            elif k in (2,5) or (k==3 and j==1):
                mask.fill_(False)
            raw=stage['coefficients'][0]['flat'][idx].flatten()
            sol=stage['materials'][:,13-j,0]
            assert torch.equal(sol,raw) and torch.equal(sol,torch.where(mask,.75,ref))
            comp.append(int(mask.sum()))
        levels[h[1]['asset']]=comp
    print(json.dumps(dict(source=PROOF,states=levels,solver=NATIVE,api=RIGID,n=len(r['events'])),sort_keys=True))


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
