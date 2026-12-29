"""Write the training-data enrichment audit from published group totals."""
from hashlib import sha256
import json,sys
from pathlib import Path
import numpy as np

NAMES=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def report(root):
    raw=(root/'riskEnrich110.json').read_bytes()
    d=json.loads(raw)
    assert d['columns']==['contact','other_safety','timeout','failed']
    assert d['ref']==sha256((root/'riskMatch109.json').read_bytes()).hexdigest()
    rows=d['windows']
    assert list(rows)==['88','92','96','100']
    for key,row in rows.items():
        a=row['groups']
        assert row['start']==int(key)-4 and a['all']['n']==262144
        for k,left,right in [('all','seen','no_contact'),('no_contact','other_only','success_only')]:
            assert a[k]['n']==a[left]['n']+a[right]['n']
            for w in ['p','q']:
                for x in ('mass','events'):
                    np.testing.assert_allclose(a[k][w][x],np.add(a[left][w][x],a[right][w][x]),rtol=1e-10)
        for g in a.values():
            assert abs(g['within']*g['mass_ratio']-g['multiple'])<1e-10
            for w in ('p','q','q_matched'):
                m=g[w]
                np.testing.assert_allclose(m['events'],np.multiply(m['mass'],m['conditional']))
                assert abs(sum(m['events'][:3])-m['events'][3])<1e-8
            x=sum(t['p']['mass']*t['q']['conditional'][0] for t in g['tasks'].values())
            assert abs(g['within_task']*g['p']['events'][0]-x)<1e-8

    print('# 只按总风险多抽开局，会多遇到多少超力？\n')
    ratios=[r['groups']['all']['multiple'] for r in rows.values()]
    assert all(r['groups']['no_contact']['within_task']>1 and r['groups']['no_contact']['multiple']<1 for r in rows.values())
    print(f'**现有 criticality 抽样已经让训练多见了 {min(ratios)-1:.0%}–{max(ratios)-1:.0%} 的超力。** 这部分净增来自以前发生过超力的初态。模型在没有超力记录的初态里也能挑出风险较高的，但抽到这一组的机会变少了。\n')
    print('## 每万次开局会遇到多少次失败\n')
    print('每窗保留相同的训练轨迹，把每个初态接下来 4,000 轮内的超力次数除以完成局数。左侧按五任务各占两成、任务内初态等权折算，右侧按窗首实际使用的风险抽样表折算。最后一列直接数原训练线上每万次完成局的超力，包含窗中刷新。\n')
    print('| 千轮 | 超力 | 超力增幅 | 其他安全失败 | 纯超时 | 超力占全部失败 | 实际超力 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,row in rows.items():
        a=row['groups']['all']
        p,q=a['p']['events'],a['q']['events']
        fields=[f'{p[j]:.2f} → {q[j]:.2f}' for j in range(3)]
        print(f"| {row['start']}–{k} | {fields[0]} | {a['multiple']-1:+.1%} | {fields[1]} | {fields[2]} | {p[0]/p[3]:.2%} → {q[0]/q[3]:.2%} | {row['observed_contact_safety_failed'][0]:.2f} |")

    print('\n## 模型能找到没有超力记录的危险初态吗？\n')
    print('以 76 千轮开始可追溯的记录为准，每窗使用开窗前全部完成局分组。例如 96 千轮用 76–96 千轮的历史。无超力组里包含有过越界或超时的初态，全胜组是其中从未记录过任何失败的子集。\n')
    print('| 千轮 | 历史 | 初态数 | 抽到这组的概率 | 只在组内抽一万次的超力 | 固定组内任务占比后增幅 | 全库抽一万次中来自这组的超力 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for k,row in rows.items():
        for label,name in [('有超力','seen'),('无超力','no_contact'),('其中全胜','success_only')]:
            a=row['groups'][name]
            p,q=a['p'],a['q']
            print(f"| {row['start']}–{k} | {label} | {a['n']:,} | {p['mass']:.2%} → {q['mass']:.2%} | {p['conditional'][0]:.2f} → {q['conditional'][0]:.2f} | {a['within_task']-1:+.1%} | {p['events'][0]:.2f} → {q['events'][0]:.2f} |")
    g=rows['100']['groups']['no_contact']
    print(f"\n以 96 千轮为例。无超力组内，风险抽样每万次遇到的超力增加 {g['within']-1:.1%}。把五任务在这个组内的占比固定回原值，增幅仍有 {g['within_task']-1:.1%}。但抽到这组的机会相对减少 {1-g['mass_ratio']:.1%}。两项相乘，全库抽样中来自这组的超力反而减少 {1-g['multiple']:.1%}。")
    print('\n## 96–100 千轮分任务核对\n')
    print('各格固定任务和历史分组，只比较一万次组内抽样下的超力次数。\n')
    print('| 任务 | 全部 | 有过超力 | 没有超力记录 | 其中全胜 |')
    print('|---|---:|---:|---:|---:|')
    for name,t in zip(NAMES,d['tasks'],strict=True):
        line=[]
        for h in ('all','seen','no_contact','success_only'):
            r=rows['100']['groups'][h]['tasks'][t]
            line.append(f"{r['p']['conditional'][0]:.2f} → {r['q']['conditional'][0]:.2f}")
        print('| '+name+' | '+' | '.join(line)+' |')
    print('\n## 这项比较能说明什么\n')
    print('风险抽样一半按全库初态均匀抽，一半按预测总失败风险抽。平均每万次开局来自某组的超力数，等于抽到该组的概率乘组内每万次的超力数。固定任务占比一列只改同一组同一任务内的抽法，排除了抽到某个任务更多的影响。')
    print('\n这些是同一条训练线上固定初态频率的描述性换算。无记录指可查历史内没有该事件，初态本身被抽到过，且更早的经历未知。结果支持模型在没有直接超力记录时也有排序能力，无法据此断定模型使用了哪种相似性，或预测换掉抽样方式后重训的成功率。')
    print('\n实际训练会按目标概率除以抽样概率给样本加权。多遇到某类失败和增加它在训练目标中的份额是两件事。[同风险配对](RISK_MATCH_CN.md)检查原因信息，[接触力加权实训](FORCE_RESULT_CN.md)检查改变目标份额后的效果。[逐组数据](riskEnrich110.json) · [计算程序](risk_enrich.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]))
