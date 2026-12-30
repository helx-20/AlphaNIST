"""Index the 40 recorded batches in their original trial order, without choosing by outcome."""
import sys,json,torch,hashlib
from pathlib import Path
from case_check import batches,digest,SEEDS,COLLECTOR,KEY,MODEL
from case_original import classify,FLAGS
from case_lift import draw,LANES,BLOCK
import numpy as np


def index(root):
    total=np.zeros((5,5),int)
    files=[]
    for order,seed in enumerate(SEEDS):
        f=root/'fiveBanks'/str(seed)/'bank.pt'
        bank=torch.load(f,map_location='cpu',weights_only=True)
        h=digest(f)
        for b,(prior,s,t) in enumerate(batches(root,seed,'policy')):
            assert t['bank']==h and t['seed']==seed+b
            np.testing.assert_array_equal(prior['slots'],draw(bank['cells'],seed+b))
            assert prior['lane']==list(range(LANES))
            outcome=classify(np.asarray(prior['outcome'],bool),np.asarray(prior['length']))
            matrix=np.bincount(5*outcome+s['code'],minlength=25).reshape(5,5)
            total+=matrix
            act=s['aux'][:,7:].copy()
            files.append(dict(order=order,group=b,proof=t,orig=matrix.tolist(),
                action=hashlib.sha256(act.tobytes()).hexdigest()))
    assert total.sum()==102400 and total[0,0]==101771 and total[0,1:].sum()==233
    assert total[1:,0].sum()==219 and total[1:,1:].sum()==177 and len(files)==40
    return dict(records=files,summary=total.tolist(),source=COLLECTOR,model=MODEL)


if __name__=='__main__':
    torch.set_num_threads(2)
    payload=index(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(payload,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(digest(Path(sys.argv[2])),len(payload['records']),payload['summary'])
