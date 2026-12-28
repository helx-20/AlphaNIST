"""Render the disjoint, frozen-actor replay trial in parameter space."""
from pathlib import Path
import sys,json,math
from hashlib import sha256
from balance_update_stats import run
import numpy as np


def get(root):
    file=root/'updateGram97formal.json'
    raw=json.loads(file.read_bytes())
    pilot=json.loads((root/'updateGram97pilot.json').read_bytes())
    res=json.loads((root/'updateResults97.json').read_bytes())
    assert res['source']==sha256(file.read_bytes()).hexdigest() and res==run(file)
    assert pilot['part']=='pilot' and [x['index'] for x in pilot['rows']]==[975000,975001]
    assert raw['actor']==pilot['actor']==res['actor'] and pilot['network']==raw['network']
    assert pilot['methods']==raw['methods']==['time','shuffle','balance']
    assert pilot['size']==raw['size']==1749136 and res['n']==len(raw['rows'])==96
    e=max(y['worst'] for x in pilot['rows'] for y in x['cards'])
    assert 0<=e<.0001 and all(y['worst'] is None for x in raw['rows'] for y in x['cards'])
    return res,raw,e


def render(res,raw,e):
    t=res['rows']
    p=res['pieces']
    assert res['codes']=='CRB' and len(t)==13
    for idx in range(3):
        assert math.isclose(sum(p[k][idx] for k in ('pool','group','permutation')),p['variance'][idx],rel_tol=1e-10)
    for m in 'CR':
        key='B'+m+'_'
        net=sum(t[key+k]['point'] for k in ('pool','group','permutation'))
        assert math.isclose(net,t[key+'variance']['point'],rel_tol=1e-9,abs_tol=1e-9)
        assert math.isclose(net+t[key+'bias2']['point'],t[key+'mse']['point'],abs_tol=1e-9)
    for k,h in [('half',-50),('reduced',0)]:
        assert res[k]==all(t['B'+m+'_'+w]['hi']<h for m in 'CR' for w in ('variance','mse'))
    def ci(k):
        x=t[k]
        return f"{x['point']:+.3f}% [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    rates=np.array([r['rates'] for r in raw['rows']])
    assert rates.shape==(96,3,20) and np.all((rates>1e-6)&(rates<.011))
    if res['half']:
        answer='平衡分组对两种对照的策略参数增量方差、含偏移误差均降低一半以上。'
    elif res['reduced']:
        answer='一次完整更新的方差与含偏移误差均比两种对照低，四项同时减半的条件没有通过。'
    elif all(t['B'+m+'_'+w]['lo']>0 for m in 'CR' for w in ('variance','mse')):
        answer='平衡分组完成 20 步更新后，策略参数增量的方差和含偏移误差都高于原始顺序和随机分组。'
    else:
        answer='未能确认一次完整更新的方差与含偏移误差对两种对照都下降。'
    print('# 四份数据选一份，20 步以后参数还会少波动吗\n')
    print('**'+answer+'** 冻结的 84,000 轮起点与[整段检验](BALANCE_RESULT_CN.md)相同，'
          '另取 96 个池，不复用那一次的轨迹。原始顺序 C、随机分组 R、平衡分组 B 各取四组，'
          '每组按两个随机顺序分别运行一次原 PPO，12 组共 24 次都从同一个模型和优化器状态开始。'
          '只看策略可训练参数增量，包括动作标准差。这里没有累积训练 96 轮。\n')
    print('## 总变化\n')
    print('差值按对应对照的总方差归一，负值表示降低。含偏移误差等于这一组的方差加上平均增量相对对照的偏移平方。'
          '偏移平方用不同池之间的内积估计，有限样本允许出现负数。真偏移接近零时，这一项的留一区间不能作为等价证明。\n')
    print('| 比较 | 参数增量方差变化 | 均值偏移平方占比 | 含偏移误差变化 |')
    print('|---|---:|---:|---:|')
    for m in 'CR':
        print('| B 对 '+m+' | '+' | '.join(ci('B'+m+'_'+s) for s in ('variance','bias2','mse'))+' |')
    print(f'| R 对 C | {ci("RC_variance")} | — | — |')
    print('\n## 三项波动的来源\n')
    print('每个格子都是方差迹。两次随机顺序的均值仍含顺序噪声，按[预定公式](BALANCE_UPDATE_CN.md)扣除。'
          '允许扣除后的分量估计为负。末列为每池四组两次共八条学习率序列在全部时刻的平均。\n')
    print('| 取数 | 换池 | 同池选组 | 组内打乱 | 合计 | 学习率均值 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,label in enumerate(('原序 C','随机 R','平衡 B')):
        print('| '+label+' | '+' | '.join(f'{p[k][i]:.7g}' for k in ('pool','group','permutation','variance'))+
              f' | {rates[:,i].mean():.6g} |')
    print('\n以下三项均除以对应对照的总方差，三列相加为上表的方差变化，区间端点不相加。\n')
    print('| 比较 | 换池变化 | 选组变化 | 打乱变化 |')
    print('|---|---:|---:|---:|')
    for m in 'CR':
        print('| B 对 '+m+' | '+' | '.join(ci('B'+m+'_'+s) for s in ('pool','group','permutation'))+' |')
    print(f'\n两个短测池回放相同排列的最大参数增量相对差 {e:.3g}。正式池对 13 项一起留一，用 10,000 次共同高斯乘子，'
          f'95% 同时临界倍数 {res["critical"]:.6f}。原 PPO 的梯度裁剪、非线性和学习率调整都保留。'
          '此处未计算归一化缓冲区变化，不能替代长期续训成功率或训练种子间的比较。')
    print('\n[方案](BALANCE_UPDATE_CN.md) · [短测](updateGram97pilot.json) · '
          '[逐池记录](updateGram97formal.json) · [结果](updateResults97.json)')


if __name__=='__main__':
    render(*get(Path(sys.argv[1])))
