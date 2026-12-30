"""Read back exact ceiling counts. These describe four fixed evaluations, without statistical extrapolation."""
from pathlib import Path
import json,sys
from apex_grid import digest
from apex_persist import HASH,SRC,TASKS

NAMES=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def report(root):
    assert digest(root/SRC)==HASH
    a=json.loads((root/SRC).read_bytes())
    b=json.loads((root/'apexPersist97.json').read_bytes())
    assert b['source']==HASH and a['n']==102400 and a['rates']==[.4,.5,.6,1.]
    c=a['totals']
    t=b['totals']
    assert c['oracles']==[364,353,116,104] and c['slots']==37530 and c['failure']==[371,364,380,786]
    assert t['observed']==175 and t['slots']==50 and (t['single'],t['sometimes'],t['always'])==(3,30,17)
    assert (t['common'],t['first'],t['first_force'],t['by_32'],t['always_cases'])==(104,22,22,76,62)
    assert (c['held_failure'],c['held_common_failure'])==(396,376) and c['held_vs_common'][1][0]==99
    assert c['held_vs_common'][0][1]==119 and sum(c['constant'])==99
    assert c['constant'][1:]==[49,34,16] and c['mix']==5 and c['same_force_stage']==46
    assert (c['failures_by_mask'][7],c['failures_by_mask'][15])==(17,104)
    print('# 只在四档推理噪声里选，最高能到哪里')
    print()
    print('**即使事先知道每次试验在四档下的结局，逐次选最好的，仍有 104 次全部失败，成功率上限 99.8984%。** '
          '达到 99.9% 最多能失败 102 次。这一上限只适用于第 92 千轮动态重开模型和手里这批记录。换模型、随机种子、动作或噪声方案，都要重新测量。')
    print()
    print('## 选档时能看到什么信息')
    print()
    print('下面前四行用结局倒推，刻意给选档最有利的条件。留出检验则每次遮住一个库，按其他四个库的成功次数选，打平取较大的倍率。')
    print()
    print('|可用的信息|失败次数|成功率|含义|')
    print('|---|---:|---:|---|')
    for label,x,note in zip(('全体固定一档','每个任务一档','每个初态一档','每个试次一档','留出一库，统一选档','留出一库，分任务选档'),
               c['oracles']+[c['held_common_failure'],c['held_failure']],
               ('事后选 0.5','事后选，五个任务分别挑','事后选，同一初态多次试验共用一档','事后选，每次试验都可换档',
                '用另外四库整体选择','用另外四库逐任务选择'),strict=True):
        print(f'|{label}|{x}|{(a["n"]-x)/1024:.4f}%|{note}|')
    print()
    print('实际按任务选时，比统一选多救回 99 次，也多丢掉 119 次，净少成功 20 次。即使看过全部答案才给各任务选档，也只比固定 0.5 少失败 11 次。'
          '四成、五成、六成三档全败的有 121 次，其中 17 次在原噪声下成功。')
    print()
    print('## 四档全败发生在哪里')
    print()
    print('|任务|固定五成失败|按初态事后最少失败|四档全败|涉及初态|均为超力|均为其他安全失败|均为超时|原因变化|')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    def row(label,d):
        o=d['oracles']
        v=[o[0],o[2],o[3],d['persistent_slots'],*d['constant'][1:],d['mix']]
        assert sum(v[4:])==v[2]
        print('|'+label+'|'+ '|'.join(map(str,v))+'|')
    for k,name,item in zip(TASKS,NAMES,a['tasks'],strict=True):
        assert k==item['name']
        row(name,item)
    row('合计',c)
    print()
    print('同一试次指同库、同任务、同一初态的同一道试验，保留五库的全部 102,400 次。'
          '在四档都超力的 49 次中，46 次都发生在同一时间段，分段取前 5 步、第 6–32 步、其后。')
    print()
    print('## 同一初态多次尝试，还会都失败吗')
    print()
    print('|任务|只测一次的初态|多测且每次全败的初态|多测且有时能成功的初态|全败试次均在首步超力|均在前 5 步内失败|均在前 32 步内失败|')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,d in zip([*NAMES,'合计'],[*(b['tasks'][k] for k in TASKS),t],strict=True):
        print('|'+name+'|'+'|'.join(str(d.get(k,0)) for k in ('single','always','sometimes','first_force','by_five','by_32'))+'|')
    print()
    print('37,530 个初态中有 50 个出现过四档全败，合计测了 175 次。17 个重复测过的初态每次都全败，合计 62 次。另有 30 个初态既出现过全败，也出现过至少一档成功。只测过一次的 3 个无法判断重复性。后三列按试次计算，范围相互嵌套。')
    print()
    print('**对后续数据选择的启发**是同时保留两类训练样本。反复早败的初态有助于检查首步决策和接触状态，时好时坏的初态有助于区分同一初态在不同动作下的表现。'
          '现有五库只作诊断，不把这些初态或结局放进训练。留出一库也没有消除事先选模型和倍率范围的影响。')
    print()
    print('可复核[原始四档汇总](apexGridCheck97.json)、[四档组合计数](apexCeiling97.json)、[重复次数和失败时钟](apexPersist97.json)、[按槽计算](apex_ceiling.py)和[按步数计算](apex_persist.py)。')


if __name__=='__main__':
    report(Path(sys.argv[1]))
