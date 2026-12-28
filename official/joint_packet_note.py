"""Report two outcomes of actual training; replay variance does not enter the success gate."""
from pathlib import Path
import sys
import numpy as np
from dense_stage_note import heading,row,ci,read,N,TASKS

CODES=('P','B','R','D','DB','DRand')
METHODS=('plain','formed','mixed','deepbag','dbalance','dshuffle')
PAIRS=('DB_D','DB_DRand','DRand_D','DB_B','DB_P','DB_DRand_B_R','DB_D_B_P')
AGES=(85,86)
PARENT='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'


def evidence(root,n):
    pair=read(root/f'JointPair86U{n}.json')
    assert pair['updates']==n and pair['parent']==PARENT and pair['solver_faults']==0
    assert pair['training_steps']==n*8192*32 and pair['sampled_steps']==4*pair['training_steps']
    assert pair['deepbag']=='b9f75a7ea11376fe6b8d7adc999f34c6f0e2e02df5db5485b1c08f8bf05dab15'
    out={}
    for m,k in zip(METHODS[4:],CODES[4:],strict=True):
        one=read(root/f'{m.capitalize()}GrowplainS80U{n}.json',pair['receipts'][m])
        assert one['method']==m and one['code']==pair['code'] and one['age']==84000+n
        assert one['parent']==PARENT and one['updates']==n and one['solver_faults']==0
        assert one['model']['optimizer_steps']==20*(84000+n+1)
        full=one['total']
        assert full['steps']==pair['sampled_steps'] and full['selected']==pair['training_steps']
        assert len(one['ranks'])==2 and [x['seed'] for x in one['ranks']]==[80,81]
        assert all(sum(x['pick_counts'])==n for x in one['ranks'])
        for col in ('by_task','selected_by_task'):
            np.testing.assert_array_equal(full[col],np.sum([x[col] for x in one['ranks']],0))
        a,b=np.array(full['by_task']),np.array(full['selected_by_task'])
        assert a.shape==(5,4) and b.shape==(2,5) and a[:,0].sum()==full['steps']
        assert a[:,2].sum()==full['failed'] and b.sum()==full['selected'] and b[1].sum()==full['selected_failures']
        assert (a[:,0]>=b.sum(0)).all() and (a[:,2]>=b[1]).all()
        out[k]=one
    for col in ('initial','first','reference','sim','bank','initial_lr'):
        assert out['DB'][col]==out['DRand'][col]
    assert out['DB']['ranks'][0]['pick_counts']==out['DRand']['ranks'][0]['pick_counts']
    return pair,out


def check(q,totals):
    assert q['seed']==980097 and q['trials']==N and q['slots']==37530
    assert q['groups']==[[c,a] for c in CODES for a in AGES] and q['family']==len(q['items'])==21
    mat=np.array(q['counts'])
    assert mat.shape==(3,5,12) and (mat>=0).all() and (mat.sum(0)==N//5).all()
    for i,(c,a) in enumerate(q['groups']):
        rec=totals[c,a]
        assert sum(rec['by_task'])==rec['success']
        np.testing.assert_array_equal([rec[t] for t in ('by_task','safety','timeout')],mat[:,:,i])
    for key in PAIRS:
        c,d,*extra=key.split('_')
        v=[]
        for a in AGES:
            z=totals[c,a]['success']-totals[d,a]['success']
            if extra:
                i,j=extra
                z-=totals[i,a]['success']-totals[j,a]['success']
            v.append(z/1024)
        for j,x in zip((*AGES,'mean'),[*v,np.mean(v)],strict=True):
            z=q['items'][f'{key}_{j}']
            assert np.isclose(x,z['pp'],atol=1e-11,rtol=0.)
            if z['joint'] is not None:
                np.testing.assert_allclose(z['joint'],x+np.array([-1,1])*z['se']*q['critical'],atol=1e-11)
            else:
                assert z['se']<1e-10
        if extra:
            continue
        e,f=[N-totals[m,86]['success'] for m in (c,d)]
        g=q['end_failure_ratio'][key]
        assert (g is None if not min(e,f) else np.isclose(g,e/f))
    ok=all(q['items'][k+'_mean']['joint'] is not None and q['items'][k+'_mean']['joint'][0]>0 for k in PAIRS[:2])

    assert ok==q['improved']
    return ok


def load_run(root):
    pair,training=evidence(root,2000)
    q=read(root/'jointFull86.json')
    totals={}
    for age in AGES:
        f=f'jointPoint{age}.json'
        p=read(root/f,q['inputs'][f])
        old=read(root/f'densePoint{age}.json')
        base=read(root/f'packetPoint{age}.json')
        assert p['order'][:2]==old['order'][:2] and p['order'][:4]==base['order']
        assert p['slots']==37530 and p['trials']==N and p['at']==age*1000
        assert p['order']==['s84plain84',f'w88plain{age}',f'b86formed{age}',f'b86mixed{age}',
                            f'w88deepbag{age}',f'b86dbalance{age}',f'b86dshuffle{age}']
        for c,label in zip(('S',*CODES),p['order'],strict=True):
            t=p['totals'][label]
            if c in ('S','P','D'):
                assert t==old['totals'][label]
            elif c in ('B','R'):
                assert t==base['totals'][label]
            elif age==86:
                assert t['sha']==training[c]['model']['sha']
            if c=='S':
                assert t['sha']==PARENT and t['success']==101378 and totals.setdefault(('S',84),t)==t
            else:
                assert p['target'][c]==(N-t['success']<=102)
                totals[c,age]=t
    passed=check(q,totals)
    return pair,training,q,totals,passed


def main(root):
    pair,training,q,t,passed=load_run(root)
    print('# 加份训练库上，平衡分组能否继续提高成功率\n')
    print('**'+('平衡分组的两点平均成功率同时超过两组对照。' if passed else '未证实平衡分组的平均成功率同时超过两组对照。')+'** '
          '按[预定方案](BALANCE_DENSE_CN.md)，在 21 项同时区间中，只用 DB 对 D 和 DB 对 DRand 两个平均差判定，二者下端均须大于零。'
          '达到 99.9% 需每 102,400 局失败不超过 102 局。'
          +('有检查点达到，另需独立确认。' if any(N-z['success']<=102 for z in t.values()) else '本轮没有检查点达到。'))
    print('\n原库三组为 P、B、R。以七倍额外份额加密训练初态的三组为 D、DB、DRand。P 和 D 都直接用一批数据。其余四组先按当前策略连续收四批，再等概率抽一组。'
          'B 和 DB 按 32 步轨迹的梯度方向和大小做平衡，R 和 DRand 随机分组。各组从 84 千轮同一模型续训，训练设置、每轮入选数据量和五库初态一致，评测各用模型自身的原始噪声。'
          'DB 对 DRand 检查平衡本身，DB 对 D 检查整套分组，DRand 对 D 检查多采和打散。交互项比较分组的效果随训练库如何变化。')
    print('\n## 五库成功率\n')
    heading(['组','85 千轮','86 千轮','两点均值','相对起点平均多成功（局）'])
    for m in CODES:
        w=np.array([t[m,a]['success'] for a in AGES])
        row([m,*[f'{v/N:.4%}' for v in w],f'{w.mean()/N:.4%}',f'{w.mean()-101378:+.1f}'])
    print('\n起点实测 101,378 局成功，1,022 局失败。下表为左组减右组的成功率差，单位为百分点。\n')
    heading(['对照','两点均值','85 千轮','86 千轮'])
    for k in PAIRS:
        v=k.split('_')
        name='−'.join(v) if len(v)==2 else f'({v[0]}−{v[1]})−({v[2]}−{v[3]})'
        row([name,*[ci(q['items'][f'{k}_{j}']) for j in ('mean',*AGES)]])
    print(f'\n每轮在五库各任务内按初态槽配对重抽，同一槽全部试次、两轮和六组共用一份重抽结果。'
          f'共 37,530 个槽，5,000 次重抽，种子 980097，95% 同时临界倍数 {q["critical"]:.5f}。区间不含重新训练的变异。')
    print('\n## 失败局数\n')
    heading(['组','千轮',*TASKS,'安全失败','纯超时','合计'])
    for c,a in [('S',84),*[(c,a) for c in CODES for a in AGES]]:
        z=t[c,a]
        row(['起点' if c=='S' else c,a,*[20480-v for v in z['by_task']],sum(z['safety']),sum(z['timeout']),N-z['success']])
    print('\n## 实际送入训练的数据\n')
    print(f'DB、DRand 各采 {pair["sampled_steps"]:,} 步，在前两千轮六组各给 PPO {pair["training_steps"]:,} 步，2,000 次更新，40,000 次优化器步。'
          '入选失败数只统计入选片段上的失败终止帧，可能没有该局前缀，不能作为完整失败轨迹数。\n')
    heading(['组','候选失败数','入选失败数','入选比例','末点七关节平均噪声','末点夹爪噪声'])
    for c,r in training.items():
        u=r['total']
        row([c,f'{u["failed"]:,}',f'{u["selected_failures"]:,}',f'{u["selected_failures"]/u["failed"]:.3%}',
             f'{r["model"]["arm_std"]:.6f}',f'{r["model"]["gripper_std"]:.6f}'])
    print('\n首批两卡各自 32 个动作中，DB 与 DRand 不同的步数为 '+'、'.join(str(x['changed']) for x in pair['action_changes'])+
          '。首动作和所核验的随机状态一致，物理轨迹可以不同。投影用保存并还原随机状态的方式隔离，'
          '没有消耗训练随机流，原方案中“投影用独立随机流”的表述过强。'
          '冻结检验中的整批梯度方差降幅不能直接换算为训练收益。')
    print('\n[配对结果](jointFull86.json) · [第 85 千轮](jointPoint85.json) · [第 86 千轮](jointPoint86.json) · '
          '[训练记录核验](JointPair86U2000.json) · [平衡组](DbalanceGrowplainS80U2000.json) · [随机组](DshuffleGrowplainS80U2000.json)')


if __name__=='__main__':
    main(Path(sys.argv[1]))
