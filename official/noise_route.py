"""Run a sealed pair in the stock 15 s evaluation with pre-action routing."""
import os
from pathlib import Path
import sys

import torch

from bridge_rules import EVAL,RISK,RFILE,OFILE,ORIGINAL,source,authorize,table,digest
from high_router import Router


def build(src):
    assert digest(src)==EVAL
    source=src.read_text()
    edits=[
        ('weights_only=False','weights_only=True'),
        ('    actor.eval()', '    actor.eval()\n'
         '    assert env.clip_actions is None and int(env.max_episode_length)==375\n'
         '    global router\n'
         "    router=Router(actor,alternate,risk_file,spec['level'],\"step\",env.device,n)"),
        ('        a = actor(obs, stochastic_output=True)', '        a = router.forward(t,obs)'),
        ("    d['raw_over_09_10'] =", "    d['gate']=router.save(output.parent/f'gate-{seed}.pt',keep,length)\n"
         "    d['raw_over_09_10'] ="),
        ('        json.dump(result,f,allow_nan=False)', '        json.dump(dict(**result,routing=spec),f,allow_nan=False)')]
    for old,new in edits:
        assert source.count(old)==1
        source=source.replace(old,new)
    return compile(source,str(src)+'[route]','exec')



def setup(root,name,code,seed,card):
    assert not any(os.getenv(k) for k in ('CAPTURE_DIR','RESET_TRIAL','REPEAT_SOURCE','NIST_ACTION_TAIL','NIST_VALUE_AUDIT'))
    assert torch.cuda.device_count()==1 and torch.cuda.current_device()==0
    assert torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 4090 D'
    assert os.environ['CUDA_VISIBLE_DEVICES']==card[1]
    assert os.environ['BRIDGE_HOST']==card[0]
    out,level,d=authorize(root,name,code,seed,card)
    a,b,risk=root/OFILE,root/source(root,name)['path'],root/RFILE
    assert digest(a)==ORIGINAL and digest(b)==d['new'] and digest(risk)==RISK
    bank=table(root/'training',seed)
    d.update(level=level,implementation=digest(Path(__file__).with_name('list.sha')))
    os.environ.update(MODEL=str(a),MIXED_BANK=str(bank),BANK_SHA256=d['bank'],
                      FIVE_QUICK='1',FIVE_SECONDS='15',LANES='2560',NIST_CAP='0.9',NIST_REWARD='five',
                      EVAL_SEED=str(seed),NIST_EVAL_COOL='1',NIST_EVAL_MARGIN='1',RESULT=str(out/'trials.json'))
    out.mkdir(parents=True,exist_ok=False)
    print('BRIDGE_START',name,code,level,seed,d['new'],flush=True)
    return b,risk,d


if __name__=='__main__':
    assert len(sys.argv)==6
    alternate,risk_file,spec=setup(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5])
    sys.argv=sys.argv[:1]
    exec(build(Path(os.environ['BRIDGE_PIN'])/'evaluate.py'),globals())
