"""Legacy W trajectory. Read only the original staged checkpoints with release markers."""
import json,hashlib,sys
from pathlib import Path
import torch

FINGERPRINTS={113:'f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5',114:'6abf1ff55bee19655bfeb970566c7738e8efae0e58c16decec73cb490bff2f75',
              115:'85fe6b352de787cc7bcf96ae6639186bd5f9798f44988a266e8271bcec92058a',
              116:'f61d606c9544d15260aada82be35f9b836f12277463c82359156171e578c9c2e'}
LOG='969f8d46f53d56faebd626b2dfc368313ecd45d05870afccdeed04ec7e4f2e09'


def read(home):
    label='BendwGrowplainS94U4000'
    f=home/'work'/'NIST-official'/(label+'.log')
    packet=f.read_bytes()
    receipt=json.loads(f.with_suffix('.json').read_bytes())
    assert hashlib.sha256(packet).hexdigest()==receipt['log']=='950c3a6ef7a95cc945be16355c511167cd6aeb8b296699f145d3fa88d6d53f68'
    proof=packet.splitlines(keepends=True)
    idx,=[i for i,s in enumerate(proof) if s.startswith(b'VERIFIED ') and b'model_116000.pt ' in s]
    assert hashlib.sha256(b''.join(proof[:idx+1])).hexdigest()==LOG
    lines=[r.split() for r in f.read_text().splitlines() if r.startswith('VERIFIED ')]
    assert all(len(row)==4 for row in lines)
    data=[]
    for k in range(113000,116001,200):
        x,=(home/'work'/'jobs'/label).glob('logs/rsl_rl/nist/*/model_'+str(k)+'.pt')
        sha=hashlib.sha256(x.read_bytes()).hexdigest()
        if k%1000==0: assert FINGERPRINTS[k//1000]==sha
        row,=[r for r in lines if r[1]==str(x)]
        assert int(row[2])==(k-112000)*128 and 0<=int(row[3])-int(row[2])<=384
        pkt=torch.load(x,map_location='cpu',weights_only=True)
        assert pkt['iter']==k
        z=pkt['actor_state_dict']['distribution.std_param']
        assert z.shape==(8,) and torch.isfinite(z).all() and (z>0).all()
        opt=pkt['optimizer_state_dict']
        assert [int(p['step']) for p in opt['state'].values()]==[20*(k+1)]*45
        data.append(dict(sha=sha,iteration=k,sd=z.tolist(),lr=opt['param_groups'][0]['lr']))
    return dict(tag=label,source=LOG,series=data)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(read(Path(sys.argv[1]))))
