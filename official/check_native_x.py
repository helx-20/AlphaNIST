"""Replay the first real four-rank point, including the step number in the returned summary."""
from pathlib import Path
import sys,json,torch
from native_panel import panel

if __name__=='__main__':
    torch.set_num_threads(2)
    result,slots,outcomes=panel(Path(sys.argv[1]),'gdna',114)
    assert result['at']==114000 and result['arm']=='gdna' and slots.shape==(5,5,4096)
    assert outcomes.shape==(*slots.shape,4) and result['trials']==102400
    expected=json.loads((Path(sys.argv[2])/'point140gdna114.json').read_bytes())
    assert json.loads(json.dumps(result))==expected
    print('Reproduced 114000 on all five banks')
