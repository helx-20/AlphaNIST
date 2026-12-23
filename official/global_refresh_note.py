"""Reconcile each updated scoring network with the ranking and the actual reset table."""
from pathlib import Path
import json
import math
import sys


LABEL={'flowplain':'只重采初态','flowtree':'初态加分裂'}


def measure(folder,n):
    def get(name):
        return json.loads((folder/name).read_bytes())
    first=get('global55both.json')['training']['poolplain55']
    previous=get('rank63u5000r0.json')
    assert previous['log']==first['log'] and previous['policy']==first['sha']
    assert previous['final_start']==31650 and previous['through']==55000
    assert len(previous['models'])==1
    ref=get('flowPair36.json')['reference']
    assert previous['reference']==ref['sha']
    fits={k:[] for k in LABEL}
    assert n in (1,2)
    for j in range(1,n+1):
        ranks=get(f'rank63u5000r{j}.json')
        assert len(ranks['models'])==1+2*j
        assert dict(ranks,models=ranks['models'][:-2])==previous
        previous=ranks
        for name,row in zip(LABEL,ranks['models'][-2:],strict=True):
            data=get(f'verify{name}u5000r{j}.json')
            assert data['method']==name and len(data['models'])==j
            assert data['models'][:-1]==fits[name]
            assert data['ends']==[64000*(i+1) for i in range(j)]
            assert len(data['offsets'])==2 and all(len(o)==j for o in data['offsets'])
            m=data['models'][-1]
            f=m['fit']
            before=fits[name][-1]['fit']['current'] if j>1 else ranks['models'][0]['classifier']
            assert f['previous']==before and f['reference']==ranks['reference']
            assert row['fit']==name and row['retrospective'] and row['model']==m['sha']
            assert row['classifier']==f['current'] and row['at']==f['at']==64000*j
            assert f['at']-f['stop']==350 and f['stop']-f['hold']==1600 and f['hold']-f['first_birth']==14400
            assert len(m['q'])==5 and abs(sum(m['q'])-1)<1.e-10
            for key in ('initial','uniform'):
                for t in ('before','after'):
                    v=f[t][key]
                    assert len(v['tasks'])==5 and math.isclose(
                        sum(x['hit'] for x in v['tasks'])/sum(x['bad'] for x in v['tasks']),v['coverage'])
            fits[name].append(m)
    return previous,ref,fits


def render(folder,n):
    r,ref,fits=measure(folder,n)
    p=lambda z:f'{100*z:.2f}%'
    print('# 全库训练期间更新 criticality')
    print()
    print('两条训练分别更新自己的三分类器。每条已完成的路径贡献首帧和一个均匀抽取的动作前状态，两帧都用整条路径的结局。先把两帧损失取均值，再乘开局时的 $p/q$ 和分支权重。训练数据来自两卡，不涉及路由验证表或正式测试表。')
    print()
    print('## 按时间留出的近期路径')
    print()
    print('按开局时刻划分，训练取 14,400 步内的开局，随后 1,600 步的开局留出。最后留足 350 步让路径结束。同一初态可能重复出现。下表在每个任务内部取分数最高的 1% 权重，再合并计算这部分覆盖了多少失败。分任务计算仅用于诊断。实际抽取时五项任务共用全库分布。')
    print()
    print('| 更新轮次 | 训练方法 | 拟合路径 | 留出路径 | 首帧覆盖率 | 随机帧覆盖率 | 首帧 Brier 分数 | 随机帧 Brier 分数 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for j in range(n):
        for k,v in fits.items():
            f=v[j]['fit']
            def change(frame,metric,fmt=p):
                return ' → '.join(fmt(f[t][frame][metric]) for t in ('before','after'))
            count=lambda q:sum(s[q]['paths'] for s in f['sources'])
            fields=[change(key,metric,fmt) for metric,fmt in [('coverage',p),('failure_brier',lambda x:f'{x:.5f}')]
                    for key in ('initial','uniform')]
            print(f"| {56000+2000*j:,} | {LABEL[k]} | {count('train'):,} | {count('held'):,} | "+' | '.join(fields)+' |')
    print()
    print('Brier 分数是总风险预测和实际失败标记的加权均方误差，越低越好。首轮更新后，两条训练的首帧覆盖率都上升，随机帧覆盖率都略降。两种帧上的均方误差都下降。不能据此推断逐步路由或分裂收益。')
    print()
    if n==2:
        for rows in fits.values():
            b=rows[1]['fit']
            for k in ('initial','uniform'):
                assert b['before'][k]['coverage']<b['after'][k]['coverage']
                assert b['before'][k]['failure_brier']>b['after'][k]['failure_brier']
        print('第二次更新后，两条训练的首帧和随机帧合计覆盖率都上升，四项 Brier 分数都下降。'
              '也有个别任务回落，例如只重采初态时，8 mm 杆的首帧覆盖率从 3.50% 降至 2.85%。'
              '每轮各自在同一批留出路径上比较更新前后，两轮之间的留出路径不同。')
        print()
    print('### 各任务内部最高 1% 对本任务失败的覆盖率')
    print()
    print('合计改善并不意味着每个任务同时改善。第一轮只重采初态组的 8 mm 杆首帧覆盖略降，大齿轮的随机帧覆盖在两组都升。')
    print()
    print('| 更新轮次 | 方法 | 取帧 | 大齿轮 | 16 mm 销 | 12 mm 销 | 8 mm 杆 | RJ45 |')
    print('|---:|---|---|---:|---:|---:|---:|---:|')
    for j in range(n):
        for k,v in fits.items():
            f=v[j]['fit']
            for frame,kind in [('initial','首帧'),('uniform','随机帧')]:
                columns=[]
                for task in range(5):
                    pair=[f[q][frame]['tasks'][task] for q in ('before','after')]
                    assert all(x['task']==task for x in pair) and pair[0]['bad']==pair[1]['bad']>0.
                    columns.append(' → '.join(p(x['hit']/x['bad']) for x in pair))
                print(f'| {56000+j*2000:,} | {LABEL[k]} | {kind} | '+' | '.join(columns)+' |')
    print()
    print('## 全库统一打分')
    print()
    total=r['totals']
    print(f"固定另一条只重采初态训练的首千轮记录，共 {total['complete']:,} 次留足时间的开局。每版均按全库目标概率取最高 1% 和 10%，按真实开局概率校正。更新后的模型回看这些记录，可能见过相同初态。去重列只取每个已见槽的首次开局，按目标概率计入，未见质量 {total['unseen_mass']:.4%}。")
    print()
    print('| 分类器来源 | 平均预测 | 实际失败 | 最高 1% 覆盖 | 最高 10% 覆盖 | 去重后最高 1% 覆盖 |')
    print('|---|---:|---:|---:|---:|---:|')
    for a in r['models']:
        v=a['per_episode']
        name='更新前' if 'at' not in a else f"{54000+a['at']//32:,}，{LABEL[a['fit']]}"
        z=[v['predicted'],v['observed'],v['top']['0.01']['coverage'],v['top']['0.1']['coverage'],
           a['first_per_slot']['top']['0.01']['coverage']]
        print('| '+name+' | '+' | '.join(map(p,z))+' |')
    print()
    if n==2:
        print('第二次更新的两版分类器回看首千轮时，最高 1% 的覆盖率都超过第一次。扩大到最高 10%，'
              '只重采初态组从 29.59% 降到 28.91%，分裂组从 28.94% 升到 29.13%。'
              '此处看的是同一批历史开局，后续开局的识别率需要单独计算。')
        print()
    print('### 全库最高 1% 捕获的失败来自哪里')
    print()
    print('分母是五个任务的全部加权失败，各列相加得到上表最高 1% 的覆盖率。首轮两版增加的覆盖主要来自大齿轮，16 mm 销和 8 mm 杆对总覆盖的贡献都下降。')
    print()
    print('| 分类器来源 | 大齿轮 | 16 mm 销 | 12 mm 销 | 8 mm 杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    for a in r['models']:
        name='更新前' if 'at' not in a else f"{54000+a['at']//32:,}，{LABEL[a['fit']]}"
        h=a['per_episode']
        assert list(h['by_task'])==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
        xs=[v['global_top1_captured'] for v in h['by_task'].values()]
        assert abs(sum(xs)-h['top']['0.01']['coverage'])<1.e-10
        print('| '+name+' | '+' | '.join(f'{100*x:.3f}%' for x in xs)+' |')
    print()
    print('## 更新后各任务的开局概率')
    print()
    print('每槽概率是全库均匀和首帧总风险各占一半。任务份额由各自槽数和风险自然汇总。这里是分布给出的概率，实际开局次数受随机抽样和每局时长影响。')
    print()
    print('| 分类器来源 | 大齿轮 | 16 mm 销 | 12 mm 销 | 8 mm 杆 | RJ45 |')
    print('|---|---:|---:|---:|---:|---:|')
    print('| 更新前 | '+' | '.join(map(p,ref['q']))+' |')
    for j in range(n):
        for k,v in fits.items():
            print(f'| {56000+2000*j:,}，{LABEL[k]} | '+' | '.join(map(p,v[j]['q']))+' |')
    print()
    print('[方案](GLOBAL_CN.md) · [策略五库结果](GLOBAL_EVAL_CN.md) · [分类器重训复核](flow_proof.py) · [全库重算](global_transfer.py) · [制表](global_refresh_note.py)')
    for i in range(1,n+1):
        print()
        print(f"第 {i} 次更新的[只重采初态](verifyflowplainu5000r{i}.json)、[加分裂](verifyflowtreeu5000r{i}.json)和[统一排名](rank63u5000r{i}.json)记录。")


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))
