"""Render the registered primary and two supplementary tests after binding the raw pool records."""
import json
from pathlib import Path
import numpy as np
from prefix_shadow_stats import METHODS, summarize
from clean_shadow_stats import MEASURES,ARMS,N

HOME=Path(__file__).resolve().parent
LABEL=dict(zip(METHODS,('原排列','每遍重排','四批重抽','配额乱序','配额交错','配额择序','整卡交错','整卡前缀平衡'),strict=True))
START={'base':'原分布','both':'关键度表'}
FAMS=(('main','四行一组',60),('supplement','整卡分配',20),('prefix','整卡前缀平衡',20))


def read():
    docs=[]
    for arm in ARMS:
        d=json.loads((HOME/f'cleanShadow{arm.title()}Formal130.json').read_bytes())
        pilot=json.loads((HOME/f'cleanShadow{arm.title()}Pilot130.json').read_bytes())
        for obj,label,n in ((pilot,'pilot',1),(d,'formal',24)):
            assert obj['tag']=='Shadow130'+label.title()+arm.title()+'d'
            assert obj['mode']==label and obj['count']==n and obj['method']==arm
            assert obj['methods']==list(METHODS) and len(obj['files'])==4*n
        assert all(d[key]==pilot[key] for key in ['actor','law','risk','screen','solver'])
        assert d['launch']!=pilot['launch'] and d['solver']=='29cc2e3c5c5bec538ee36e5a7b35475e427b91e3a79472fa220009191c266b8d'
        assert d['actor']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa' and d['screen']=='63ced9898430846558861e9382797f93da7394ffd276be57e7ee205bf3b2c7d1'
        assert d['risk']==('0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801' if arm=='both' else '-')
        assert d['law']=={'base':'dd04b20ad01dbabd4480d91d235b03037dcf260222efea38f38afb5d1608d834','both':'2e46933a7e59ec445661e1a672b9efc7455a1b1dd0f0d9ff2ad0677d3156e1c3'}[arm]
        docs.append(d)
    assert docs[0]['solver']==docs[1]['solver']
    a=summarize(docs)
    b=json.loads((HOME/'cleanShadowResult130.json').read_bytes())
    assert json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
    return b


def table(cols,values):
    print('|'+ '|'.join(cols)+'|')
    print('|'+ '|'.join('---' for _ in cols)+'|')
    for row in values:
        assert len(row)==len(cols)
        print('|'+ '|'.join(map(str,row))+'|')
    print()


def number(r):
    a,b=r['interval']
    return f"{r['ratio']:.3f} [{a:.3f}, {b:.3f}]"


def origin(d,tag,arm):
    k=d['descriptive'][arm+'_'+str(tag)]
    return np.array(k['order'])[:,0],np.array(k['total'])[:,0]


def report(d):
    print('# 梯度重采样在一整轮 PPO 更新后还剩多少收益\n')
    checks={}
    for key,_,num in FAMS:
        a=d[key]
        assert a['reps']==10000 and len(a['results'])*len(MEASURES)==num
        for name,r in a['results'].items():
            assert r['passed']==all(r[x]['interval'][1]<1 for x in ('delta_total','delta_mse'))
            print_name,method,_,ref=name.split('_')
            if ref=='same':checks[print_name,method]=r
    assert len(checks)==14
    winners=[START[arm]+'的'+LABEL[m] for (arm,m),r in checks.items() if r['passed']]
    print('与原排列逐一比较，14 个组合中有 '+str(len(winners))+' 个同时降低整轮参数变化的总方差和计入平均方向变化后的误差。')
    if winners:print('通过两项判据的组合有'+ '、'.join(winners)+'。')
    else:print('这批数据还不能确认整轮收益。')
    print('这些结果衡量一次更新的波动。五库成功率另测，不能从此表换算。\n')
    print('## 首小批和整轮的差别\n')
    print('从同一个 84,000 轮模型出发，每种开局采 24 个双卡数据池。每个数据池保留前 32 步和第 65 至 96 步。每段用同一批数据做八种排列，每种独立抽两次，每次都恢复原模型和优化器，再连续执行 20 次小批更新。以下以第 65 至 96 步为主，前 32 步只辅助解释。两种开局各自和本组原排列比较。\n')
    rows=[]
    for arm in ARMS:
        for tag,period in ((0,'1–32'),(64,'65–96')):
            w,v=origin(d,tag,arm)
            rows.append([START[arm],period,f'{w[0]/v[0]:.2%}',f'{w[1]/v[1]:.2%}',f'{v[0]:.6g}',f'{v[1]:.6g}'])
    table(['开局','步数','首批梯度中排列占比','参数变化中排列占比','原排列首批总方差','原排列整轮总方差'],rows)
    print('排列占比回答同一批数据只换顺序会产生多少波动。总方差还包括每次采到不同轨迹的影响。下表列出整卡前缀平衡相对原排列的点估计。正值表示减少，负值表示增加。\n')
    rows=[]
    for arm in ARMS:
        r=checks[arm,'prefix']
        rows.append([START[arm]]+[f"{1-r[k]['ratio']:+.2%}" for k in MEASURES])
    table(['开局','首批排列','首批总方差','整轮排列','整轮总方差','整轮含偏移误差'],rows)
    print('## 同池对照和区间\n')
    print('每个格子给出左侧方法除以参照方法的比值和 95% 同时区间，1 表示持平，越小越好。首批测策略梯度，整轮测策略参数位移。最后一列把两种方法的平均参数位移之差的平方范数加回分子。打勾要求末两列区间上端都严格小于 1，判定使用未舍入值。\n')
    for key,name,num in FAMS:
        a=d[key]
        print('### '+name+'\n')
        print(f"共 {num} 项，变动项 {a['varying']} 项，联合临界倍数 {a['critical']:.5f}。\n")
        rows=[]
        for k,r in a['results'].items():
            arm,m,_,ref=k.split('_')
            rows.append([START[arm],LABEL[m]+' / '+LABEL[ref]]+[number(r[x]) for x in MEASURES]+['✓' if r['passed'] else '—'])
        table(['开局','方法 / 参照','首批排列','首批总方差','整轮排列','整轮总方差','整轮含偏移误差','通过'],rows)
    print('## 计算和边界\n')
    print('同池两次抽签的向量记 X、Y，排列方差 W 取各池两者差的平方范数的一半再平均。两次平均的跨池样本方差加 W/2 得到一次抽签的总方差 V。两个方法在第 i 池的两次平均之差记 Dᵢ。不同池 Dᵢ 和 Dⱼ 的内积取平均，估计平均方向差的平方范数。该估计在有限样本下允许小于零。\n')
    print('两种开局各按双卡数据池逐一剔除，用留一法估标准误。10,000 次正负号重抽中，同一池的八个方法和每种两次抽签始终成组。原 60 项、整卡 20 项和前缀 20 项按各自预先指定的范围分别控制多重比较。区间不含训练种子差异。\n')
    print('开局从筛查后的初态出发，关键度组按目标概率与实际抽取概率之比补权。各方法在固定模型下为每个小批补回原池平均梯度的期望。做完一次更新后参数已变，梯度期望的结论不能直接延伸到后续更新。\n')
    print('复算顺序为用 prefix_shadow_stats.py 读取 cleanShadowBaseFormal130.json 与 cleanShadowBothFormal130.json，输出 cleanShadowResult130.json，再由 clean_replay_note.py 从逐池内积重算并核对全部指标。')

if __name__=='__main__':report(read())
