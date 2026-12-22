"""Check signs, matched training references and the live-to-final handoff."""
from copy import deepcopy
import numpy as np
from parallel_report import check_stage, signature, comparisons


def rejects(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('bad input accepted')


def test_node():
    import hashlib
    from parallel_report import LAB, BASE, EVALUATOR, Trial, provenance, evaluation_log
    t=Trial('ordinary',966,36)
    stamp=hashlib.sha256(b'/runs').hexdigest()
    head=f'HOST_RUN {t.stem} 0 1 {LAB} {BASE}'
    path=f'/runs/{t.stem}/logs/rsl_rl/nist/a_five_4096_0'
    checked=f'VERIFIED {path}/model_53036.pt 1152 1500'
    provenance([head,checked],t,stamp)
    for header in [[],[head,head],[head.replace(' 0 1 ',' 2 3 ')],[head[:-1]]]:
        rejects(lambda:provenance(header+[checked],t,stamp))
    for bad in [checked.replace('/runs','/other'),checked.replace(t.stem,'other'),
                checked.replace('53036','53035')]:
        rejects(lambda:provenance([head,bad],t,stamp))
    rows=[f'HOST_EVAL start 1 {LAB} {BASE} {EVALUATOR} sha bank /runs/e51-start',
          *['EVAL_DONE 2560 x']*8,'EVAL_FILES start data sums','EVAL_VERIFIED start 1']
    args=('start','start','sha','bank','data','sums',stamp)
    evaluation_log(rows,*args)
    for bad in [rows[1:],rows+[rows[0]],rows[:-1],rows[:8]+rows[9:],
                rows[:-2]+['EVAL_FILES start other sums',rows[-1]]]:
        rejects(lambda:evaluation_log(bad,*args))


def test():
    test_node()
    ranks=[dict(seed=k,bank=str(k),material='m',initial=str(k+1)) for k in (970,971)]
    c=dict(name='ordinary',arm='control',stem='a',ranks=ranks,updates=36,start='old',
           model={'sha':'x'},total={'steps':9437184},initial_lr=.01,entropy=0,solver_faults=0)
    m=deepcopy(c)
    m.update(name='mean',arm='tree',stem='b',model={'sha':'y'})
    stage=dict(final_audit_required=True,control='a',method='b',ranks=signature(c))
    check_stage(stage,c,m)
    for k in ranks[0]:
        bad=deepcopy(m)
        bad['ranks'][0][k]=None
        rejects(lambda:check_stage(stage,c,bad))
    rejects(lambda:check_stage(dict(stage,final_audit_required=False),c,m))
    rejects(lambda:check_stage(stage,c,dict(m,total={'steps':0})))
    slots=np.arange(5*4096).reshape(5,-1)//128
    y={k:np.zeros((5,4096),dtype=np.uint8) for k in ('ordinary','mean','score','start','history')}
    y['ordinary'][:,0:5]=1
    y['mean'][:,2:8]=1
    y['history'][:]=1
    z=comparisons(y,slots)
    assert len(z)==7
    gap=z['mean_minus_ordinary']
    assert (gap['net'],gap['won'],gap['lost'])==(5,15,10)
    assert z['score_minus_ordinary']['net']==-25
    assert z['history_minus_start']['macro']['interval']==[100.,100.]
    assert z['score_minus_start']['macro']['pp']==0.
    y['mean'][0,0]=2
    rejects(lambda:comparisons(y,slots))


if __name__=='__main__':
    test()
    print('PARALLEL_REPORT_OK')
