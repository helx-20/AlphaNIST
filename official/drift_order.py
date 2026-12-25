"""Transport frozen 72k heads to 80k. Only the two cost coefficients are re-estimated."""
import hashlib
import json
import math
from pathlib import Path
import torch
from refit_head import PRICE
from refit_order import RefitOrder

ACTOR='b5373acce6ddee743417717374a997c7ed2d325c73ffe12eec20e222052e8f31'
NETS='33d73453eeef8eece977158500f45328084158e8dd676406c8f264e6550f9a49'
LAW='06faf427e585840bf13bf05f02ce392a02c63aaed0a263839b6230aff52b29a3'
RISK='7a2931a661cf3364890c522182cba91a2047b2236c49c0d6a8540a30f6ce1fbe'
ENCODER='96defe3661785423e646c0c0d6503721a0bc373a58ea1809f7142909cdc71b9b'
PARENT='db17ca0e3d8fbc2ec5a28dbddf785390b87e07a49324130d864ad2716d4e3f2b'
IDENTITY=(ACTOR,NETS,LAW,RISK)
# The 80k risk net controls opening probabilities only. Both heads retain this 72k encoder.
TRAINING=('ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0',
          'e4e53b0c898c6fc6976962874b2e6fa55c5ce35341efdf51b6cb832bb9d62472',
          '77f3550d887db248dedce4ec35a218d6d08a689a157bdc20d12f283483628531',
          '11bda3b76752cfe7e5bf8379561fbbb49d1d5df26537ecf8f35c8150def8042a')
LR=3.375000233063474e-05
STEP=1600020
CHECK=19900
FIT=19000
QUOTE=19020
PILOT=19910
FORMAL=(('First',19100),('Second',19196),('Third',19292))
NAMES=('old32','new8','price8','scale8')
SAME=(PRICE,)*4
PRECISION=dict(matmul='high',allow_tf32=True,full_backward=False)


class DriftOrder(RefitOrder):
    columns=4
    layout=((32,0),(8,1),(8,2),(8,3))
    labels=NAMES


def check_precision(full_backward):
    value=dict(matmul=torch.get_float32_matmul_precision(),
               allow_tf32=torch.backends.cuda.matmul.allow_tf32,full_backward=full_backward)
    assert value==PRECISION and full_backward is False and value['allow_tf32'] is True,value
    return value


def quote(mean,real,pred):
    assert len(mean)==15 and len(real)==3 and len(pred)==2
    c,v=mean[:2]
    d,g=real[:2]
    length,saving=pred
    assert all(math.isfinite(x) and x>0 for x in (c,v,d,g,length,saving))
    a=g/saving
    b=d/length
    rates=[PRICE,PRICE,v/c,(v/c)*b/a]
    assert all(math.isfinite(x) and x>0 for x in [a,b,*rates])
    return dict(a=a,b=b,rates=rates)


def prices(path,stamp,center,code):
    blob=Path(path).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==stamp
    r=json.loads(blob)
    assert (r['mode'],r['count'],r['version'],r['center']['sha'])==('price',32,code,center)
    assert tuple(r[k] for k in ('policy','nets','table','risk'))==IDENTITY
    assert tuple(r['arms'])==NAMES and tuple(r['rates'])==SAME and r['decision']=='0'*64
    assert [(t['index'],t['rank']) for t in r['records']]==[(i,j) for i in range(QUOTE,QUOTE+32) for j in (0,1)]
    detail=r['detail']
    by=detail['schedules']
    assert by['new8']==by['price8']==by['scale8']
    assert all(detail['overlap'][i][j]==by['new8']['n']>0 for i in (1,2,3) for j in (1,2,3))
    check=quote(detail['mean'],by['new8']['real'],by['new8']['pred'])
    assert check==r['quote']
    return tuple(check['rates'])


def rescore(pred,w,base,*,rates):
    assert rates[:2]==(PRICE,PRICE) and len(rates)==4
    assert pred.shape==(len(w),2,2) and base.shape==(len(w),2)
    h=pred[:,1,0]*w.double().square()
    d=pred[:,1,1]
    return torch.column_stack((base,h-rates[2]*d,h-rates[3]*d))
