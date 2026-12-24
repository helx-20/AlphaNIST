"""Publish training-only evidence for the frequency comparison, independently of five-bank outcomes."""
import hashlib
import json
import math
from pathlib import Path
import sys

from frequency_clock import SEEDS,TRIALS,LOCK,action_match


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(folder):
    data=read(folder/'frequencyClock68.json')
    lock=folder/'finishParents65.json'
    parent=read(lock)['growplain']
    assert data['source']==sha(lock)==LOCK
    assert data['actor']==parent['actor'] and data['table']==parent['table']
    assert data['order']==list(data['results'])==list(TRIALS)
    assert [r['seed'] for r in data['ranks']]==list(SEEDS)
    for r in data['ranks']:
        assert r['common']==min(r['sizes']) and r['common_first']==min(r['prefixes'])
        assert 4096<=r['same_tick']<=r['common_first']<r['common']
    sources=[]
    for i,(key,(name,revision,edges)) in enumerate(TRIALS.items()):
        f=folder/(name+'.json')
        train=read(f)
        sources.append(train['actions'])
        z=data['results'][key]
        assert z['stem']==train['stem']==name and train['code']==revision
        assert z['audit']==sha(f) and z['log']==train['log']
        assert z['model']==train['model']['sha'] and train['start']==data['actor']
        assert train['reference']['table']==data['table'] and train['bank']==data['bank']
        assert z['starts']==sum(train['total']['draws'])==sum(r['sizes'][i] for r in data['ranks'])
        assert z['raw_failures']==train['total']['failed']
        assert [r['records'][i] for r in data['ranks']]==[r['record'] for r in train['ranks']]
        d=z['timing']
        assert 0<d['ordinary']<d['seconds'] and math.isclose(d['share'],d['excess']/d['seconds'])
        assert tuple(p['at'] for p in d['events'])==edges==tuple(p['at'] for p in train['changes'])
        for row in d['events']:
            assert row['iteration']==64000+row['at']//32
            assert row['base']>0 and row['actual']>0
            assert math.isclose(row['excess'],round(row['actual']-row['base'],3))
        assert math.isclose(sum(p['excess'] for p in d['events']),d['excess'],abs_tol=1.e-9)
    assert data['actions']==action_match(*sources)
    a,b=data['results'].values()
    assert math.isclose(b['timing']['excess']-a['timing']['excess'],data['excess_change'],abs_tol=1.e-9)
    return data


def render(folder):
    data=validate(folder)
    print('# 更新频率补测的实际开销和抽样核对\n')
    print('两条训练从同一份 64,000 轮策略、优化器状态和首帧抽样表开始。'
          f'把更新间隔从 2,000 轮缩至 1,000 轮后，5,000 轮中更新风险模型的估计额外用时相差 '
          f'**{data["excess_change"]:+.2f} 秒**。每条均采集 1,310,720,000 个仿真步。\n')
    print('| 更新间隔 | 迭代耗时之和（分钟） | 单轮中位数（秒） | 更新额外用时（秒） | 占比 | 开局 | 失败路径 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    labels=dict(two='2,000 轮',one='1,000 轮')
    for k,z in data['results'].items():
        d=z['timing']
        print(f'| [{labels[k]}]({z["stem"]}.json) | {d["seconds"]/60:.2f} | {d["ordinary"]:.2f} | '
              f'{d["excess"]:+.2f} | {d["share"]:.3%} | {z["starts"]:,} | {z["raw_failures"]:,} |')
    print('\n| 更新间隔 | 轮次 | 该轮（秒） | 邻近 40 轮中位数（秒） | 差值（秒） |')
    print('|---|---:|---:|---:|---:|')
    for k,z in data['results'].items():
        for w in z['timing']['events']:
            print(f'| {labels[k]} | {w["iteration"]:,} | {w["actual"]:.2f} | {w["base"]:.3f} | {w["excess"]:+.3f} |')
    print('\n日志按每轮计时，覆盖模型拟合、重打分、换表及同步。差值以相邻前后各 20 轮作参照，多卡负载、读写也可能影响差值。'
          '全程迭代时间之差还包含普通迭代速度差，计时器之外的启动、传输、测试等用时未计入。\n')
    print('## 两条训练是否使用同一批抽样随机数？\n')
    print('| 卡上种子 | 2,000 轮组首段开局 | 1,000 轮组首段开局 | 首段共同槽号数 | 其中同一步出生 | 全程共同随机数个数 |')
    print('|---|---:|---:|---:|---:|---:|')
    for r in data['ranks']:
        print(f'| {r["seed"]} | {r["prefixes"][0]:,} | {r["prefixes"][1]:,} | {r["common_first"]:,} | '
              f'{r["same_tick"]:,} | {r["common"]:,} |')
    print('\n首段含首批开局及第 32,000 步重置。按逐卡开局序号对齐到两条中较短的一侧，全程共同部分的开局随机数完全一致。'
          '首段尚未换表，共同部分的初态槽号也逐个相同。之后各按实际换表位置重算了每次开局的槽号。'
          '开局序号相同不保证在相同步数、相同的仿真环境中开始。\n')
    print('| 卡上种子 | 动作采样前状态一致 | 采样后状态一致 | 动作指纹一致 | 更新前状态一致 |')
    print('|---|---:|---:|---:|---|')
    for row in data['actions']:
        eq='是' if row['same_update'] else '否'
        print(f'| {row["seed"]} | {row["before"]["same"]}/32 | {row["after"]["same"]}/32 | {row["actions"]["same"]}/32 | {eq} |')
    print('\n这张表只覆盖第一次 PPO 更新前的 32 步。每条训练都核对了相邻两步间采样随机数状态的衔接。'
          '即使随机数状态一致，物理仿真的微小差异也可能改变动作。')
    print('\n[比较方案](FREQUENCY_CN.md) · [数据](frequencyClock68.json) · [复算](frequency_clock.py) · [测试](test_frequency_clock.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
