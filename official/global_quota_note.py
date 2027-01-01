"""From signed Gram receipts to first-batch and linear-moment bounds."""
from pathlib import Path
import sys
import json
from math import isclose


def report(root,key):
    row=json.loads((root/f'cleanGlobal{key}130.json').read_bytes())
    src=json.loads((root/f'clean{key}PilotPhase130.json').read_bytes())
    assert row['tag']==src['tag'] and src['updates']==[1,8]
    assert [r['hash'] for r in row['rows']]==[z['hash'] for v in src['points'] for z in v['ranks']]
    assert [(r['update'],r['seed']) for r in row['rows']]==[(u,k) for u in (1,8) for k in (80,81)]
    def method(b,d):
        a=[q[b] for q in row['rows']]
        for r in a:
            assert len(r['energy'])==len(r['used'])==20 and all(x>=0 for x in r['energy'])
            assert sum(r['used'])==131072 and sum(i*y for i,y in enumerate(r['used'],1))==20*131072//d
            assert r['prices'][0]<=r['prices'][1]*(1+1.e-12)
            assert len(r['upper'])==5 and r['upper'][3]<1.e-16
            assert isclose(sum(y*(20/k-1) for k,y in enumerate(r['energy'],1))/131072**2,r['proxy'],rel_tol=1.e-12)
        # For d=8 only, hypothetical four independent sets of offsets on two copies of today's data.
        cap=[sum(x['upper'][j] for x in a)/(2*d) for j in [0,1,2,4]]
        e=sum(sum(x['energy']) for x in a)
        return cap,sum(x['used'][-1] for x in a)/524288,sum(x['energy'][-1] for x in a)/e
    old=[]
    for j,scheme in enumerate(['repeat','phase']):
        t=src['average'][scheme]
        first=sum(z['old'][j] for z in row['rows'])/8
        assert isclose(first,t['prefix'][0],rel_tol=1.e-10)
        old.append([first,t['prefix'][3],t['prefix'][9],t['m20']])
    return old,method('four',4),method('eight',8)


def show(root):
    names=('原分布','关键度')
    data=[report(root,k) for k in ('Rows','Both')]
    print('# 梯度最大的几行，能否每个小批都用')
    print()
    print('四行一组时，即使某一行的梯度特别大，另外三行也至少各占一次，所以它最多进 17 个小批。改成整卡分配后，有的行可以在 20 个小批里各出现一次。每次给它较小的权重，既保留累计贡献，又消除这一行进不进小批的随机性。')
    print()
    print('用改进仿真器两组八轮短测已保存的第 1、8 轮做离线核算。固定这一刻的所有策略梯度，按含熵项的梯度向量计算。没有新增仿真或训练。')
    print()
    print('|开局|分配|每批都进的行占比|这些行占梯度平方和|首批方差上界|相对四行配额的最低降幅|')
    print('|---|---|---:|---:|---:|---:|')
    for name,(old,a,b) in zip(names,data,strict=True):
        print(f'|{name}|两卡整卡|{a[1]:.2%}|{a[2]:.2%}|{a[0][0]:.6f}|{1-a[0][0]/old[1][0]:.2%}|')
    print()
    print('## 保持每批 65,536 行')
    print()
    print('每卡 131,072 行。两卡每卡每批取四分之一，四卡每卡每批取八分之一。用 d 表示 4 或 8。每行的配额 n 介于 1 与 20 之间，每卡配额总数是行数乘 20/d。先给每行一次，每多给一次的优先级是该行梯度的模长平方除以 n(n+1)。选择优先级最高的剩余名额，得到使各行模长平方除以 n 的总和最小的整数解。这个目标没有计入同批各行的协方差。')
    print()
    print('按次数分层，层内洗牌，连续写出每行的 n 张票，按每排 20 张排成矩阵。每轮独立随机选择起始列，再按固定交错顺序遍历全部 20 列。由于一行的票连续且不超过 20 张，同一列不会抽到重复的行。任一指定小批抽中该行的概率为 n/20。')
    print()
    print('每次使用的权重是原权重乘 20/(dn)。按小批行数求平均后，每行的期望系数恢复为原权重除以池大小。二十批的平均在固定参数下逐行精确还原。各卡权重相同，四卡时四张卡的原池等权合并。此结论不要求不同批之间相互独立，也不保证参数不断变化后的更新路径相同。')
    print()
    print('## 同一批记录上的条件方差')
    print()
    print('|开局|抽法|首批|前四批均值|前十批均值|末次一阶矩|')
    print('|---|---|---:|---:|---:|---:|')
    for name,(old,a,b) in zip(names,data,strict=True):
        for label,v in zip(('原排列','四行配额','整卡上界','四卡折算上界'),old+[a[0],b[0]],strict=True):
            print('|'+name+'|'+label+'|'+('|'.join(f'{t:.7f}' for t in v))+'|')
    print()
    print('原排列和四行配额以当时的四行分组为条件，采用已存内积精算。整卡上界也计入层内洗牌的波动。末次一阶矩固定每行梯度，权重按 0.1 乘 0.9 的剩余步数次方计算。二十批均值的条件方差四种均为零。')
    print()
    print('四卡折算仅为算例。把现有两卡数据各用两次，四张卡独立抽签。这样可以比较每卡抽得更少的代价，不能据此声称采集到两份独立数据。真正四卡训练时，每轮仿真从 262,144 步增加到 524,288 步。只有新增数据带来的池间波动减少超过额外的抽样波动，合起来才有收益。')
    print()
    print('## 不知道跨组梯度方向，怎样给出上界')
    print()
    print('同一层有 m 行，次数都为 n，总梯度平方和为 E。记 b 为 20 个小批在统计量中的系数。固定起始列后，层内某个位置的误差系数 z 等于该位置占到的小批的 b 之和乘 20/n，再减全部 b 之和。')
    print()
    print('令 z̄ 为该层 m 个位置的平均。均匀洗牌后，层内随机项的方差等于 Σ(z−z̄)²/(m−1) 乘该层中心化后的梯度平方和。中心化只会减小平方和，可以用 E 代替。若 m 为 1，这一项为零。各层洗牌独立，所以方差相加。')
    print()
    print('各层剩下的均值项共享起始列，不能当作独立。每层误差向量的长度至多为 |z̄|√(mE)。按最不利的同向情况将各层长度上界相加，再平方。把它与洗牌方差上界相加，平均 20 种起始列，除以每卡行数的平方，最后按各卡独立起始列和等权平均合并。')
    print()
    print('global_quota_replay.py 核对原始内积，global_quota.py 复算票数与上界。test_global_quota.py 枚举四行 969 种、八行 50,388 种分配，并在小例上遍历层内排列与所有起始列。')


if __name__=='__main__':
    show(Path(sys.argv[1]))
