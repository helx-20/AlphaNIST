"""After the pilot has stopped, replay full-lane predictor calls using the same GPU type."""
import sys,json
from pathlib import Path
import torch
from variance_check import exact
from variance_report import CODE,MODEL
from variance_order import CHECK,PILOT
from stream_read import locate,sha,FITTED
from refit_head import load_refit
from fork_head import load_frozen
from sense_actor import head,BUNDLE


def replay(jobs,work):
    torch.set_float32_matmul_precision('high')
    dev='cuda:0'
    assert torch.cuda.device_count()==1
    folder,cards=locate(jobs,'Judge','Pilot',4,'fz60',CODE)
    old=load_frozen(work/'forkhead76.pt',FITTED,dev)
    new=load_refit(work/'refitHead76.pt',MODEL,old,dev)
    sensor=head(work/'Sensitivity88v1Sealed.pt',dev)
    rows=[]
    for i in range(PILOT,PILOT+4):
        for rank in (0,1):
            r=json.loads((folder/f'block-{i}-{rank}.json').read_bytes())
            fp=folder/f'fit-{i}-{rank}.pt'
            assert r['sensor']==BUNDLE and r['file']==sha(fp)
            f=torch.load(fp,map_location='cpu',weights_only=True)
            exact(f,old,new,sensor,dev)
            rows.append([i,rank,r['file']])
    return dict(cards=cards,inputs=rows,per_card=len(CHECK)*4096,total=len(CHECK)*4096*len(rows),code=CODE,
                sensor=BUNDLE,refit=MODEL,base=FITTED,device=torch.cuda.get_device_name(0))


if __name__=='__main__':
    with torch.no_grad():
        print(json.dumps(replay(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
