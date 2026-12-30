"""Keep the W versus R comparison separate from changes in simulation cost."""
import sys
from pathlib import Path
import numpy as np
from dense_stage_note import read,heading,row,N,TASKS,ci
from pick_long_compare import ORDER,CODES,PAIRS,AGES,SEED,contrast,ARMS,label
from pick_bracket import compare,BASES


def account(root):
    training=[]
    totals={}
    for k in (86,88):
        both=[]
        for code,m in zip(CODES[:2],ARMS[:2],strict=True):
            parent=read(root/f'pickLong118{m}{k}.json')
            receipt=m.capitalize()+'GrowplainS'+str(k-4)+'U'
            a=read(root/(receipt+'2000.json'))
            p=read(root/(receipt+'36.json'))
            assert a['age']==1000*k+2000 and a['updates']==a['entropy_on']==2000 and not a['entropy_off']
            assert a['model']['optimizer_steps']==parent['steps']+40000
            assert a['model']['observations']==parent['count']+524288000
            assert parent['age']==k*1000 and parent['dataset']==m
            assert parent['actor']==a['start']==p['parent']
            assert parent['lr']==p['initial_lr']==a['initial_lr']
            assert len(a['refresh'])==1 and a['refresh'][0]['fit']['at']==256000
            for b in (p,a):
                assert not b['solver_faults'] and b['method']==m and b['rng_base']['ordinary']==BASES[k-4]
                assert b['sim']==p['sim'] and b['code']==p['code']
                for f in ('ratio','risk','table'):
                    assert b['reference'][f]==parent[f]
                assert b['total']['steps']==b['updates']*1048576 and b['total']['selected']==b['updates']*262144
            compare(a['actions'],p['actions'],k-4,True,True)
            both.append(a)
            v=a['total']
            assert v['failed']==v['safety']+v['timeout'] and 0<v['selected_failures']<=v['failed']
            for f in ('by_task','selected_by_task'):
                np.testing.assert_array_equal(v[f],np.sum([r[f] for r in a['ranks']],0))
            np.testing.assert_array_equal(np.array(v['by_task']).sum(0),[v[u] for u in ('steps','completed','failed','safety')])
            assert np.array(v['selected_by_task'])[1].sum()==v['selected_failures']
            training.append([code,str(k)+'–'+str(k+2),f'{v["failed"]:,}',f'{v["selected_failures"]:,}',
                             f'{v["selected_failures"]/v["failed"]:.2%}',f'{a["model"]["arm_std"]:.5f}',
                             f'{a["model"]["gripper_std"]:.5f}'])
            totals[code,k+2]=a['model']['sha']
        assert both[0]['sim']==both[1]['sim'] and both[0]['bank']==both[1]['bank']
        compare(both[0]['actions'],both[1]['actions'],k-4)
    return training,totals


def check(root,q,totals):
    assert q['trials']==N and q['slots']==37530 and q['family']==25 and q['draws']==5000
    assert q['seed']==SEED and q['groups']==[list(x) for x in ORDER]
    c=np.array(q['counts'])
    assert c.shape==(3,5,16) and (c>=0).all() and (c.sum(0)==N//5).all()
    for a in AGES:
        name=f'pickLongPoint{a}.json'
        doc=read(root/name,q['inputs'][name])
        assert doc['order']==[label(m,a) for m in ARMS]
        assert doc['at']==a*1000 and doc['trials']==N and doc['slots']==37530
        for n,code in zip(doc['order'],CODES,strict=True):
            t=doc['totals'][n]
            arr=[t[k] for k in ('by_task','safety','timeout')]
            np.testing.assert_array_equal(arr,c[:,:,ORDER.index((code,a))])
            assert sum(t['by_task'])==t['success']
            if (code,a) in totals:
                assert doc['training'][n]['sha']==totals[code,a]
    r=contrast(c[0].sum(0)*(100./N))
    assert r.keys()==q['items'].keys()
    for k,b in r.items():
        v=q['items'][k]
        assert abs(b-v['pp'])<=1e-10
        if v['joint'] is not None:
            np.testing.assert_allclose(v['joint'],b+np.array([-1,1])*v['se']*q['critical'],rtol=0,atol=1e-10)
        else:
            assert v['se']<1.01e-11
        if k in q['success_gate']:
            assert q['success_gate'][k]==bool(v['joint'] and v['joint'][0]>0)
    return c.reshape(3,5,4,4)


def render(root):
    q=read(root/'pickLongFull90.json')
    train,totals=account(root)
    c=check(root,q,totals)
    v=q['items']
    n=c.sum(1)
    w=n[0,0,2:].mean()
    r=n[0,1,2:].mean()
    def conclusion(item):
        d=v[item]['joint']
        return ('明确更高' if d[0]>0 else '明确更低' if d[1]<0 else '未分出高低') if d else '恒定'
    print('# 按优势抽片段续训到九万轮，后两点的成功率')
    print()
    print(f'89、90 千轮每点平均，按优势挑选的 W 成功率为 **{w/N:.4%}**，同采集量随机抽取的 R 为 **{r/N:.4%}**。'
          f'每 102,400 次净差 {w-r:+,.1f} 次，25 项同时区间下{conclusion("W_R_late")}。')
    print()
    print(f'W 自身后两点相对前两点变化为 {ci(v["W_change"])} 个百分点。'
          +('这段仍有明确提升。' if q['success_gate']['W_change'] else '尚无证据说明这段仍在提升。'))
    print()
    print('## 同样采四倍数据时，挑选有没有用')
    print()
    print('两卡每次采 128 步，按 32 步一段打包。W 多抽权重大、优势偏离池均值多的整段，用实际入选概率校正。R 等概率抽取。'
          '两组各留四分之一，训练设置不变。P 用原库做常规训练，A 在有成有败的起点加份并从失败前不同位置重开。P 和 A 每轮采样量都只有 W 的四分之一。')
    print()
    heading(['千轮','W 按优势','R 随机','P 常规','A 动态重开','W 比 R 多成功'])
    for j,a in enumerate(AGES):
        row([a,*[f'{int(z):,}（{z/N:.4%}）' for z in n[0,:,j]],f'{n[0,0,j]-n[0,1,j]:+,}'])
    print()
    print('## 25 项同时区间')
    print()
    print('均按成功率相减，单位为百分点。差距变化为后两点差减前两点差。W 自身的跨窗变化见开头。')
    print()
    heading(['对比','87–88 千轮','89–90 千轮','四点平均','差距变化','后两点结论'])
    for a,b in PAIRS:
        p=a+'_'+b+'_'
        row([a+' 减 '+b,*[ci(v[p+k]) for k in ('early','late','mean','change')],conclusion(p+'late')])
    print()
    heading(['对比',*[str(a)+' 千轮' for a in AGES]])
    for a,b in PAIRS:
        row([a+' 减 '+b,*[ci(v[f'{a}_{b}_{k}']) for k in AGES]])
    print()
    print('## 后两点的变化落在哪些任务')
    print()
    print('W 减 R，两个千轮平均每点的局数。安全失败、纯超时两列中，负值代表失败更少。')
    print()
    heading(['任务','成功变化','安全失败变化','纯超时变化','对 P 成功变化','对 A 成功变化'])
    d=c[:,:,:,2:].mean(3)
    for j,t in enumerate(TASKS):
        delta=d[:,j,0]-d[:,j,1]
        assert abs(delta.sum())<1.e-10
        row([t,*[f'{x:+,.1f}' for x in (*delta,d[0,j,0]-d[0,j,2],d[0,j,0]-d[0,j,3])]])
    print()
    print('## 训练时实际抽到了多少失败')
    print()
    print('每组每段 2,000 轮采 2,097,152,000 步，送入训练 524,288,000 步。入选率指候选失败终止步有多少落在入选片段中。训练后各关节噪声由模型自己学得。')
    print()
    heading(['组','千轮','候选失败','入选失败','入选率','七关节噪声均值','夹爪噪声'])
    for r in train:
        row(r)
    print()
    print('从各自 86 千轮存档续训，两次起跑都核过短测和正式的首批随机状态，88 千轮恢复本组策略、归一化、优化器和新风险表。'
          '本次延长由 85 千轮结果促成，前两点单列，未计入本次检验。')
    print()
    print('每点五库共 102,400 次，用各模型原噪声。按库、任务分层，把同初态的所有道一起抽，37,530 个初态配对重抽 5,000 次。'
          '区间只刻画评测初态波动。一次续训不能代表换随机种子后仍能复现，成功率差也不能单独证明由方差变化引起。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
