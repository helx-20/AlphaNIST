"""Render a dated summary without treating checkpoint selection as confirmation."""
from pathlib import Path
from hashlib import sha256
import sys,json

N=102400
TITLES={'ypwn85':'按优势选片，第二次','b86wpick85':'按优势选片，第一次',
        'yprn85':'随机选片，第二次','s84plain84':'共同起点','ypws85':'按优势选片，第二次',
        'close85':'旧实验，关熵收尾','moreplain69':'旧实验，关熵收尾',
        'j797four92':'动态重开','j797five92':'动态重开','u797stepwise92':'动态重开',
        'j797raw92':'动态重开','xea92':'动态重开','q92stepwise92':'动态重开'}
JOBS=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']


def row(*args):
    print('| '+' | '.join(map(str,args))+' |')


def title(*args):
    print()
    row(*args)
    row(*(['---']*len(args)))


def render(root):
    d=json.loads((root/'leaderAudit129.json').read_text())
    assert d['trials']==N and d['slots']==37530
    for f,h in d['files'].items():
        assert sha256((root/f).read_bytes()).hexdigest()==h
    data=d['rows']
    def table(cols):
        title('方法','千轮','噪声倍数','成功率','成功','超力','其他安全失败','纯超时')
        for k,s in cols:
            r=data[k]
            assert [sum(x) for x in zip(*r['by_task'])]==r['whole']
            w=r['whole']
            assert sum(w)==N
            row(TITLES[k],int(k[-2:]),s,f'{w[0]/N:.4%}',f'{w[0]:,}',*w[1:])

    assert data['ypwn85']['whole'][0]==101690 and data['j797five92']['whole'][0]==102036
    assert data['u797stepwise92']['whole'][0]==102020
    print('# 五库单点最高成功率和所用的两种采样方法')
    print()
    print('截至 2027 年 1 月 1 日 10 时 26 分（北京时间），保持开熵、只改数据的实验中，原噪声最高为 **99.3066%**，来自 85 千轮按优势挑选片段的第二次训练。允许推理时统一调低动作标准差，最高为 **99.6445%**，来自 92 千轮动态重开模型，倍率为 0.5。')
    print()
    print('对照已归档的五库汇总筛选候选，再逐局核回下列各组。每个数用五库共 102,400 次试验，五项任务各 20,480 次。每局时限 15 秒，前七关节限幅系数 0.9。安全失败优先于成功标志，超力与其他安全失败互斥计数。这里只比较同一个模型、一套固定推理倍率的完整五库成绩。事后拼接各任务或各初态的最好答案、换用其他模型噪声的诊断组都不参加排名。')
    print()
    print('## 原噪声最高的一组怎样取数')
    print()
    print('两次都从 84 千轮起步，不分裂、不读档。先按原来一半均匀、一半按风险的办法抽初态。两卡每轮连续采 1,048,576 步，按同一道连续 32 步分段。每卡从 16,384 段里取 4,096 段，两卡用 262,144 行更新。随机对照采集同样多。')
    print()
    print('优势是实际估计回报减去模型对它的预测。每段分数等于段内原权重均值乘上 32 步优势偏离全池均值的平方和开根。分数高的段更常入选，各段都有机会。入选概率为 π，每行的原权重乘 1/(4π)。这一项能还原给定池内固定值的加权平均。入选后仍会重算优势标准化和权重归一化，不能据此保证整轮参数更新无偏。')
    table([('s84plain84',1),('b86wpick85',1),('ypwn85',1),('yprn85',1),('ypws85',.6)])
    print()
    print('第一次用种子 80、81，第二次用 90、91。第二次按优势选比等概率选多成功 413 局，两次按优势选则只差 6 局。第一对种子继续练到 89–92 千轮，相对随机组平均只多成功 21.75 局，区间跨零。短期高点不能外推为持续的长训收益。')
    print()
    print('## 减噪后最高的一组怎样取数')
    print()
    print('每个初态保留一份，各任务另加原槽数七倍的份额。按先前 76–84 千轮的记录分配。初态完成 n 局、失败 f 局，分数为 f(n−f)/[n(n−1)]，不足两局取零。额外份额集中到有时成功、有时失败的初态，接着在新库上沿用风险抽样和校正。权重对应加份后的训练库，目标分布已经变化。')
    print()
    print('从头开始的训练局在第 9 步或以后发生安全失败，才可写入同卡同初态的存档。再次抽中且有档案时，一半概率读档，否则从头开始。先恢复到原失败前 4 步，指定重试成功就往失败处靠近一级，失败或超时就退远一级，在 2、4、8 步之间移动。保留原剩余时限，从当前策略重新抽动作。正式测试全部从头开始。')
    table([('j797raw92',1),('u797stepwise92',.6),('j797five92',.5),('j797four92',.4)])
    print()
    print('这四档使用同一张评测卡和同一个训练模型。原噪声改到五成，原失败转成功 656 局，原成功转失败 234 局，净多成功 422 局，超力少 448 局，其他安全失败多 6 局，纯超时多 20 局。五成比四成多成功 7 局，比六成多 16 局，两项同时区间均包含零。轮次和倍率经过筛选。达到 99.9% 至多允许 102 次失败，五成这一点还需少 262 次。')
    print()
    print('## 为什么同一模型六成噪声还有另一条成绩')
    print()
    a=d['actor']
    pairs=d['pairs']['u797stepwise92_xea92']
    up,dn=map(sum,zip(*pairs))
    assert (up,dn)==(206,259)
    print(f'另一轮跨组比较用两张卡分摊五库，原噪声 99.2197%，六成 99.5771%。独立读回两个六成副本，策略的 {a["tensors"]} 个张量共 {a["size"]:,} 个数值逐项相同。按同库、同初态、同道配对，相对单卡那次，原失败转成功 {up} 局，原成功转失败 {dn} 局，净少成功 {dn-up} 局。即使第 3、5 库沿用同一张卡也有结局改变。只凭两次结果不能把差异全归给卡号。')
    print()
    assert tuple(map(sum,zip(*d['pairs']['j797raw92_j797five92'])))==(656,234)
    assert data['q92stepwise92']['whole'][0]==101601 and data['xea92']['whole'][0]==101967
    print('## 五个任务各失败了多少局')
    title('任务','按优势 85 原噪声失败','动态 92 原噪声失败','动态 92 五成失败','其中超力','其他安全失败','纯超时')
    for j,label in enumerate(JOBS):
        u,v,w=[data[k]['by_task'][j] for k in ['ypwn85','j797raw92','j797five92']]
        row(label,20480-u[0],20480-v[0],20480-w[0],*w[1:])
    print()
    print('## 单列的历史训练')
    print()
    print('早期风险重采样、不分裂的模型在最后 1,000 轮关闭熵奖励。推理时沿用自己的原噪声，最高为 99.3330%。这改动了训练设置，与当前全程开熵的数据实验分开看。')
    table([('moreplain69',1),('close85',1)])
    print()
    print('[两次训练](PICK_REPEAT_RESULT_CN.md) · [八点长训](PICK_END_RESULT_CN.md) · [分配初态](DENSE_BANK_CN.md) · [确定重开位置](RETRY_CLOCK_CN.md) · [四档倍率及区间](APEX_GRID_RESULT_CN.md) · [旧关熵结果](PLATEAU_OUTCOME_CN.md) · [逐局复算](leader_recount.py) · [核对表](leaderAudit129.json)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
