"""Use the same reset, action noise tape and full clipping as the wrist control."""
import os
from pathlib import Path

from policy_probe import label
from wrist_replay import Tape,apply,build,digest,SOURCE,BANK


if __name__=='__main__':
    model_key=label(os.environ['PROBE_ARM'],os.environ['PROBE_CASE'])
    case='full'
    out=Path(os.environ['RESULT'])
    assert out.parts[-4:]==('jointReplay56',model_key,case,'observations.json')
    root=out.parents[3]
    bank=root/'fiveBanks'/'8741'/'bank.pt'
    checkpoint=root/'policyProbe56'/(model_key+'.pt')
    assert bank==Path(os.environ['MIXED_BANK']) and digest(bank)==os.environ['BANK_SHA256']==BANK
    assert checkpoint==Path(os.environ['MODEL']) and digest(checkpoint)==os.environ['PROBE_SHA']
    assert [os.environ[k] for k in ('NIST_REWARD','NIST_CAP','FIVE_QUICK','FIVE_SECONDS','EVAL_SEED','LANES')]==[
            'five','0.9','1','15','8741','2560']
    assert not any(os.getenv(q) for q in ('CAPTURE_DIR','RESET_TRIAL','REPEAT_SOURCE','NIST_ACTION_TAIL','NIST_VALUE_AUDIT'))
    exec(build(Path(__file__).with_name('evaluate.py')),globals())
