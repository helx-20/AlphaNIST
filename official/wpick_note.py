"""Report two outcomes of actual training; replay variance does not enter the success gate."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import heading,row,ci,read,N,TASKS

CODES=('P','W','R')
METHODS=('plain','wpick','mixed')
PAIRS=('W_P','W_R','R_P')
AGES=(85,86)
PARENT='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'


def evidence(root,n):
    assert n in (36,2000)
    fresh=read(root/f'WpickGrowplainS80U{n}.json')
    fixed=read(root/f'MixedGrowplainS80U{n}.json',fresh['versus_R']['sha'])
    parent=read(root/'SearchGrowplainS80U4000.json',fresh['versus_P']['sha'])
    assert fresh['code']=='c55bdbd4bf7082b39a08d4097ad66e830f52e1bb'
    assert fixed['code']=='eb33ac5ef99bd01fc821cacf2dedf345d587dec9'
    for col in ('initial','first','reference','sim','bank','initial_lr','parent','start'):
        assert fresh[col]==fixed[col]==parent[col]
    assert fresh['parent']==fresh['start']==PARENT
    assert fresh['model']['sha']!=fixed['model']['sha']
    for x,k in [(fresh,'wpick'),(fixed,'mixed')]:
        assert x['updates']==n and x['method']==k and x['age']==84000+n and x['solver_faults']==0
        assert x['model']['optimizer_steps']==20*(84000+n+1)
        assert x['model']['observations']==fixed['model']['observations']
        assert [r['seed'] for r in x['ranks']]==[80,81]
        full=x['total']
        assert full['steps']==4*8192*32*n and full['selected']==8192*32*n
        assert full['failed']==full['safety']+full['timeout'] and 0<full['selected_failures']<=full['failed']
        for col in ('by_task','selected_by_task'):
            np.testing.assert_array_equal(full[col],np.sum([r[col] for r in x['ranks']],0))
        a,b=np.array(full['by_task']),np.array(full['selected_by_task'])
        assert a.shape==(5,4) and b.shape==(2,5)
        np.testing.assert_array_equal(a.sum(0),[full[k] for k in ('steps','completed','failed','safety')])
        assert b.sum()==full['selected'] and b[1].sum()==full['selected_failures']
        assert (a[:,0]>=b.sum(0)).all() and (a[:,2]>=b[1]).all()
    for r in fresh['ranks']:
        assert .125<=r['q_min']<=.25<=r['q_max']<=1 and 0<r['max_weight']<2.8
        assert 0<r['mean_ess']<=4096*32 and 0<r['original_weight']<r['pool_weight']
        assert 0<r['selected_failure_weight']<r['weight'] and 0<r['selected_failure_normalized']<=r['selected']
    return dict(training_steps=fresh['total']['selected'],sampled_steps=fresh['total']['steps']),dict(W=fresh,R=fixed)


def check(q,totals):
    assert q['seed']==118860 and q['trials']==N and q['slots']==37530
    assert q['groups']==[[c,a] for c in CODES for a in AGES] and q['family']==len(q['items'])==9
    mat=np.array(q['counts'])
    assert mat.shape==(3,5,6) and (mat>=0).all() and (mat.sum(0)==N//5).all()
    for i,(c,a) in enumerate(q['groups']):
        rec=totals[c,a]
        assert sum(rec['by_task'])==rec['success']
        np.testing.assert_array_equal([rec[t] for t in ('by_task','safety','timeout')],mat[:,:,i])
    for key in PAIRS:
        c,d=key.split('_')
        v=[(totals[c,a]['success']-totals[d,a]['success'])/1024 for a in AGES]
        for j,x in zip((*AGES,'mean'),[*v,np.mean(v)],strict=True):
            z=q['items'][f'{key}_{j}']
            assert np.isclose(x,z['pp'],atol=1e-11,rtol=0.)
            if z['joint'] is not None:
                np.testing.assert_allclose(z['joint'],x+np.array([-1,1])*z['se']*q['critical'],atol=1e-11)
            else:
                assert z['se']<1e-10
        e,f=[N-totals[m,86]['success'] for m in (c,d)]
        g=q['end_failure_ratio'][key]
        assert (g is None if not min(e,f) else np.isclose(g,e/f))
    return all(q['items'][k+'_mean']['joint'] is not None and q['items'][k+'_mean']['joint'][0]>0 for k in PAIRS[:2])


def load_run(root):
    pair,training=evidence(root,2000)
    q=read(root/'wpickFull86.json')
    totals={}
    for age in AGES:
        f=f'wpickPoint{age}.json'
        p=read(root/f,q['inputs'][f])
        old=read(root/f'densePoint{age}.json')
        assert p['order'][:2]==old['order'][:2]
        assert p['slots']==37530 and p['trials']==N and p['at']==age*1000
        assert p['order']==['s84plain84',f'w88plain{age}',f'b86wpick{age}',f'b86mixed{age}']
        for c,label in zip(('S',*CODES),p['order'],strict=True):
            t=p['totals'][label]
            if c in ('S','P'):
                assert t==old['totals'][label]
            elif age==86:
                assert t['sha']==training[c]['model']['sha']
            if c=='S':
                assert t['sha']==PARENT and t['success']==101378 and totals.setdefault(('S',84),t)==t
            else:
                assert p['target'][c]==(N-t['success']<=102)
                totals[c,age]=t
    passed=check(q,totals)
    assert passed==q['success_gate']
    return pair,training,q,totals,passed


def main(root):
    pair,training,q,t,passed=load_run(root)
    print('# 按优势抽片段后，装配成功率有没有提高\n')
    print('**'+('按优势抽片段组的两点平均成功率同时超过两组对照。' if passed else '未证实按优势抽片段组的平均成功率同时超过两组对照。')+'** '
          '按[预定方案](PICK_TRAIN_CN.md)，按优势抽片段组对原数据和随机分组的两点均差，九项同时区间下端都需大于零。'
          '达到 99.9% 需每 102,400 局失败不超过 102 局。'
          +('有检查点达到，另需独立确认。' if any(N-z['success']<=102 for z in t.values()) else '本轮没有检查点达到。'))
    print('\nP 每轮用原来的一批。W 和 R 都在每次更新前用各自当前策略连续收四批，再取四分之一。'
          'W 让原权重大、优势偏离全池均值多的片段更常入选，并按入选概率校正。R 在同样数量的 32 步片段里等概率选取。各组从 84 千轮同一模型续训，训练设置、每轮入选数据量、原噪声评测和五库初态一致。'
          'W 对 R 检查抽取和校正本身，W 对 P 检查整套方法，R 对 P 检查多采和打散。')
    print('\n## 五库成功率\n')
    heading(['组','85 千轮','86 千轮','两点均值','相对起点平均多成功（局）'])
    for m in CODES:
        w=np.array([t[m,a]['success'] for a in AGES])
        row([m,*[f'{v/N:.4%}' for v in w],f'{w.mean()/N:.4%}',f'{w.mean()-101378:+.1f}'])
    print('\n起点实测 101,378 局成功，1,022 局失败。下表为左组减右组的成功率差，单位为百分点。\n')
    heading(['对照','两点均值','85 千轮','86 千轮'])
    for k in PAIRS:
        row([k.replace('_','−'),*[ci(q['items'][f'{k}_{j}']) for j in ('mean',*AGES)]])
    print(f'\n在五库各任务内按初态槽配对重抽，同一槽全部试次、两轮和三组共用一份重抽结果。'
          f'共 37,530 个槽，5,000 次重抽，种子 118860，95% 同时临界倍数 {q["critical"]:.5f}。区间不含重新训练的变异。')
    print('\n## 失败局数\n')
    heading(['组','千轮',*TASKS,'安全失败','纯超时','合计'])
    for c,a in [('S',84),*[(c,a) for c in CODES for a in AGES]]:
        z=t[c,a]
        row(['起点' if c=='S' else c,a,*[20480-v for v in z['by_task']],sum(z['safety']),sum(z['timeout']),N-z['success']])
    print('\n## 实际送入训练的数据\n')
    print(f'W、R 各采 {pair["sampled_steps"]:,} 步，三组各给 PPO {pair["training_steps"]:,} 步，2,000 次更新，40,000 次优化器步。'
          '入选失败数只统计入选片段上的失败终止帧，可能没有该局前缀，不能作为完整失败轨迹数。\n')
    heading(['组','候选失败数','入选失败数','入选比例','末点七关节平均噪声','末点夹爪噪声'])
    for c,r in training.items():
        u=r['total']
        row([c,f'{u["failed"]:,}',f'{u["selected_failures"]:,}',f'{u["selected_failures"]/u["failed"]:.3%}',
             f'{r["model"]["arm_std"]:.6f}',f'{r["model"]["gripper_std"]:.6f}'])
    print('\n## 校正后实际读入的权重\n')
    print('每轮每卡选 131,072 行。表中权重和直接相加，末列为单轮内权重和的平方除以权重平方和，再跨轮平均。仅描述权重集中，不把同段各行当成独立试次。\n')
    heading(['种子','最小入选率','最大入选率','最大校正权重','入选原权重和','校正后权重和','全池权重的四分之一','等效行数'])
    x=training['W']
    for r in x['ranks']:
        row([r['seed'],f"{r['q_min']:.3%}",f"{r['q_max']:.3%}",f"{r['max_weight']:.5f}",
             f"{r['original_weight']:,.1f}",f"{r['weight']:,.1f}",f"{r['pool_weight']/4:,.1f}",f"{r['mean_ess']:,.1f}"])
    mass=sum(r['selected_failure_normalized'] for r in x['ranks'])/x['total']['selected']
    count=x['total']['selected_failures']/x['total']['selected']
    print(f'\nW 入选数据中失败终止帧占 {count:.5%}，按每轮 PPO 实际归一后的权重计占 {mass:.5%}。'
          '按入选概率校正能还原固定池内加和项的期望。重算优势和权重归一化、再做多步更新，仍可能改变更新的平均方向或幅度。')
    print('\n首个 32 步内，W 与 R 逐卡整批动作摘要不同的步数为 '+'、'.join(str(y['changed']) for y in x['versus_R']['actions'])+
          '。首动作和所核随机流相同，物理演化可能分开。只有一对训练种子和两个检查点，'
          '不能把冻结时的降方差幅度直接解释为成功率提升，也不能由短窗推断长训结果。')
    print('\n[配对结果](wpickFull86.json) · [第 85 千轮](wpickPoint85.json) · [第 86 千轮](wpickPoint86.json) · '
          '[按优势抽取](WpickGrowplainS80U2000.json) · [随机组](MixedGrowplainS80U2000.json) · [冻结试验](PICK_DATA_RESULT_CN.md)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
