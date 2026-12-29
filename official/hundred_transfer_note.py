"""Exploratory, no adaptation of the evaluated policies or the training data."""
import json,sys
from pathlib import Path


def lower(row):
    # Different fixed fallbacks for each task and each uninformative band.
    return sum(min(t[b]['fixed']) for b in ('singleton','tie3') for t in row['by_task'])+sum(
        row['total'][b]['common'] for b in ('tie2','unique'))


def report(root,end):
    a=json.loads((root/f'hundredTransfer{end}.json').read_text())
    assert a['end']==end and a['trials']==102400 and a['slots']==37530
    print(f'# 遮住本次结果后，同一初态还能告诉我们多少？第 {end} 千轮')
    d=a['rows']['scaled']
    y=d['total']['all']
    t=d['total']['repeated']
    print()
    print(f"六成推理噪声下，如果事先知道全部结果，每个初态都能事后挑到失败最少的一组，五库只剩 **{y['oracle_sixths']//6} 次失败**。遮住本次三组结果，用同一初态其他试次的失败数选，遇到平局均分，预计还剩 **{y['sixths']/6:.2f} 次**。固定用加份重开组有 {y['fixed'][2]} 次。")
    print()
    print(f"有同槽参照的 {t['trials']:,} 次里，三组平局 {d['total']['tie3']['trials']:,} 次，占 {100*d['total']['tie3']['trials']/t['trials']:.2f}%。下表把这些平局和没有其他试次的情况分开。")
    print()
    print("这是一项事后诊断。P 为原库续训，M 将历史上成败都有的初态加一倍，MR 用同一张表并允许从安全失败前八步重开。只取三条长线的同一检查点。每次只看同库、同任务、同初态、同噪声的其他道，隐藏本次三组的全部结局。每个试次都轮流遮一次。平局按并列组的失败指示量等权平均，所以会有小数。这里只在记录上计算假设的失败数，实际策略、推理和训练数据均保持原样。")
    print()
    labels=['没有其他道','三组平局','两组并列最少','唯一最少','有其他道合计','全部']
    keys=['singleton','tie3','tie2','unique','repeated','all']
    for k,lab in (('scaled','六成噪声'),('native','原噪声')):
        row=a['rows'][k]
        print('## '+lab)
        print()
        print('| 隐藏本次后的情况 | 试次 | 固定 P 失败 | 固定 M 失败 | 固定 MR 失败 | 平局均分预计失败 | 三组同时失败 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for b,name in zip(keys,labels,strict=True):
            u=row['total'][b]
            print(f"| {name} | {u['trials']:,} | "+' | '.join(str(z) for z in u['fixed'])+f" | {u['sixths']/6:.2f} | {u['common']} |")
        print()
        low=lower(row)
        assert low<=min(row['total']['all']['priorities'])
        print(f"即使把平局处理放得很宽，下面定义的规则在这批记录上也至少失败 **{low} 次**。")
        print()
    print('## 这个下界限制了什么？')
    print()
    print('没有其他道或三组平局时，允许每个任务、每种情况分别事后挑一个固定组。十格中每格至少失败该格三组失败次数的最小值。两组并列或唯一最少时，进一步允许预知当前结局并任选一组，仍避不开三组都失败的试次。各格互斥，直接相加就得到上面的下界。')
    print()
    print('此界只约束上述处理平局的规则。允许按状态特征、具体初态、历史失败总数等细分平局，或重训出新策略，都超出这个范围。它不能用来限制重训后的成功率。')
    print()
    print('## 六种固定平局优先序')
    print()
    print('按从左到右的顺序，只在并列最少的组中取第一组。每行使用同一顺序处理全部平局，包含没有其他道的试次。六行的均值等于平局均分。')
    print()
    print('| 固定顺序 | 六成噪声失败 | 原噪声失败 |')
    print('|---|---:|---:|')
    for i,order in enumerate(a['orders']):
        seq=' → '.join(a['groups'][j] for j in order)
        print('| '+seq+' | '+' | '.join(str(a['rows'][k]['total']['all']['priorities'][i]) for k in ('scaled','native'))+' |')
    print()
    print('同一初态的各次遮挡会复用其余结果。按表中最小值回头挑顺序会带来选择偏差，不能当成独立验证。')
    print()
    print(f"[分任务汇总和原表摘要](hundredTransfer{end}.json) · [逐道计算](hundred_transfer.py) · [原噪声交集](HUNDRED_FLOOR_{end}N_CN.md) · [六成噪声交集](HUNDRED_FLOOR_{end}S_CN.md)")


if __name__=='__main__':
    report(Path(sys.argv[1]),int(sys.argv[2]))
