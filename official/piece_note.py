"""Read both paired analyses and require a gain against both existing data selectors."""
import json,sys
from pathlib import Path
import numpy as np
from piece_stats import analyze,ARMS,PAIRS,SEED
from matched_signal import analyze as aligned


def close(new,old):
    if isinstance(new,dict):
        assert new.keys()==old.keys()
        for k,v in new.items():
            close(v,old[k])
    elif isinstance(new,(float,np.floating)):
        np.testing.assert_allclose(new,old,rtol=2e-10,atol=1.e-13)
    else:
        assert new==old


def gates(d,a):
    assert d['family']==120 and a['family']==108
    assert d['seed']==a['seed']==SEED
    assert d['paired']==a['n']==96
    assert d['boots']==a['draws']==10000
    assert d['source']==a['gram']
    assert a['pairs']==[x+y for x,y in PAIRS]
    keep=[]
    for x in ('E','S'):
        passed=True
        for y in ('W','R'):
            p=x+'_'+y+'_update'
            g=d['gate'][p]
            m=a['detail'][x+y+'_update']
            vs=[d['items'].get(p+'_'+k) for k in ['variance','error']]
            assert g['improves']==all(v is not None and v['hi']<0 for v in vs)
            assert g['halves']==all(v is not None and v['hi']<-.5 for v in vs)
            assert not m['gain'] or m['direction']
            passed=passed and g['improves'] and m['gain']
        if passed:
            keep.append(x)
    return keep


def report(d,a):
    arms=gates(d,a)
    def show(k):
        v=d['items'].get(k)
        if v is None:
            return '不可估'
        return f"{100*v['point']:+.2f}% [{100*v['lo']:+.2f}, {100*v['hi']:+.2f}]"
    def decision(p):
        g=d['gate'][p]
        return '两项减半' if g['halves'] else '两项下降' if g['improves'] else '两项升高' if g['worsens'] else '未分出'
    names=dict(E='8 步',S='单步')
    line='、'.join(names[x] for x in arms)+'抽样在原强度和投影对齐后均优于两种整段抽样，值得进一步实训。' if arms else '两种短片抽样都没有通过相对两种整段抽样的全部检查，暂不据此启动短片实训。'
    out=['# 挑数据时把 32 步拆短，完整参数更新的误差会更小吗','',
         '**'+line+'** 这里只检验固定第 84 千轮模型时一次更新的波动。能否提高成功率要另做续训。','',
         '每池先采四份数据，各自在原 32 步边界算完优势与回报。R 等概率抽整段，W、E、S 按优势分别抽 32 步、8 步、单步。四组选中同样多的行，每行用原权重除以四倍入选概率。保留原训练的优势标准化、打乱和 20 次 Adam 更新。','',
         f"96 个双卡池按池配对留一，10,000 次高斯乘子。原尺度 120 项同时区间临界值 {d['critical']:.5f}，对齐后另算 108 项，临界值 {a['critical']:.5f}。各表方括号内为 95% 同时区间，单位为右组方差的百分比。两组均值之差的平方用异池内积估计，有限样本下允许略负。",'']
    for k,title in [('update','完整参数更新'),('sweep','全批策略梯度'),('mini','首个小批梯度')]:
        out+=['## '+title,'','| 左对右 | 方差变化 | 含均值偏移的误差变化 | 原尺度判读 |','|---|---:|---:|---|']
        for x,y in PAIRS:
            p=x+'_'+y+'_'+k
            out.append(f"| {x} 对 {y} | {show(p+'_variance')} | {show(p+'_error')} | {decision(p)} |")
        out+=['']
        if k=='update':
            out+=['完整更新从相同的参数和优化器状态出发，按两套独立打乱重放并还原到单次更新。只有两项区间上端都低于零才判断下降。另需在沿参照平均方向的分量相等时，两项也下降，见[强度核对](PIECE_SIGNAL_CN.md)。','']
        if k=='mini':
            out+=['首小批条件于入选名单，用无放回等概率抽行的精确方差。下表两项相加等于完整参数更新的方差变化，均以右组完整更新的方差为分母。','',
                  '| 左对右 | 更新打乱项变化 | 其余变化 |','|---|---:|---:|']
            for x,y in PAIRS:
                p=x+'_'+y+'_update_'
                out.append(f"| {x} 对 {y} | {show(p+'order')} | {show(p+'remainder')} |")
            out.append('')
    out+=['## 入选后哪些量发生了变化','','每组共 50,331,648 行。失败行仅指原数据标记失败的动作行。抽到更多失败行或优势标准差变大，都不能单独证明学习更快。','',
          '| 组 | 入选失败行 | 校正后失败行占比 | 平均行权重 | 最小入选概率 | 优势标准差与全池之比 |','|---|---:|---:|---:|---:|---:|']
    for k in ARMS:
        q=d['coverage'][k]
        out.append(f"| {k} | {q['fail']:,} | {100*q['weighted_fail']:.4f}% | {q['mean_weight']:.5f} | {q['min_inclusion']:.5f} | {q['std_vs_pool']:.4f} |")
    out+=['','固定某行的贡献时，按入选概率回权保留期望。标准化分母随名单变化，优化器又有非线性，因此另检验均值偏移。所有组使用四倍候选池，未和只采一份的原训练比较步数效率。','',
          '[事前方案](PIECE_PLAN_CN.md) · [原始内积](pieceGram118formal.json) · [逐项区间](pieceResults118.json) · [统计程序](piece_stats.py) · [判据复算](piece_note.py)']
    return '\n'.join(out)


def render(root):
    d=json.loads((root/'pieceResults118.json').read_bytes())
    a=json.loads((root/'pieceSignal118.json').read_bytes())
    close(analyze(root/'pieceGram118formal.json'),d)
    close(aligned(root,'piece'),a)
    return report(d,a)


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    assert here==Path(sys.argv[1]).resolve()
    print(render(here))
