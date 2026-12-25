"""Summarize the exploratory midpoint without modifying the original ranking."""
from pathlib import Path
import json,sys
import numpy as np
from half_source import FILE2,HALF
from half_report import PROOF,design
from noise_grid import key
from noise_grid_note import LABEL,pct,delta
from fixed_five import verify
from state_risk import digest


def check(d,grid):
    assert verify(d)==verify(grid)
    assert d['family']==5 and d['draws']==5000 and grid['family']==36
    rules=design()
    assert d['contrasts'].keys()==rules.keys()
    rows=d['totals']
    for k in set(rows)-set(HALF):
        assert rows[k]==grid['totals'][k]
    for name,rule in rules.items():
        k,h=rule
        u,v=rows[k],rows[h]
        r=d['contrasts'][name]
        assert r['coefficients']==rule and (rule[k],rule[h])==(1,-1)
        for field,item in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            z=r[field]
            b=np.array([np.sum(t['models'][k][item])-np.sum(t['models'][h][item]) for t in d['records']])
            np.testing.assert_array_equal(z['by_bank'],b)
            np.testing.assert_array_equal(z['by_task'],np.subtract(u[item],v[item]))
            assert z['net']==int(b.sum())==sum(z['by_task'])
        c=r['clean']
        assert c['wins']-c['losses']==c['net']==u['success']-v['success']
        assert abs(c['net']/1024-c['pp'])<1.e-9
        np.testing.assert_allclose(c['joint'],c['pp']+np.array([-1,1])*d['multiplier']*c['se'])
        assert c['net']+r['safety']['net']+r['timeout']['net']==0
    return rows


def render(d,grid):
    rows=check(d,grid)
    print('# 动作噪声减半的补充检验')
    print()
    print('在[原六档](NOISE_GRID_RESULT_CN.md)中看到重采样组 0.4 与 0.6 倍只差两局后，另加 0.5 倍。以下都来自同一套五库、同一对 84,000 轮开熵模型，每格 102,400 局。')
    print()
    for k,m in HALF.items():
        diffs=[d['contrasts'][k+'_'+str(i)]['clean'] for i in (2,3)]
        beat=all(x['joint'][0]>0 for x in diffs)
        print(f"- {LABEL[m]}组减半后为 **{pct(rows[k]['success'])}**，相对 0.4 和 0.6 倍，成功局数分别变化 {diffs[0]['net']:+,}、{diffs[1]['net']:+,} 局。"+
              ('五项同时区间支持优于两侧。' if beat else '五项同时区间不足以确认优于两侧。'))
    print()
    print('| 模型 | 倍率 | 成功 | 五任务平均 | 安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|')
    names={}
    for k,m in HALF.items():
        for name,scale in [(key(m,2),'0.4'),(k,'0.5'),(key(m,3),'0.6')]:
            r=rows[name]
            names[name]=LABEL[m]+scale
            print(f"| {LABEL[m]} | {scale} | {r['success']:,} | {pct(r['success'])} | {sum(r['safety']):,} | {sum(r['timeout']):,} |")
    print()
    print('## 同一初态和随机种子配对')
    print()
    print('| 左减右 | 赢 | 输 | 成功净差 | 安全失败差 | 纯超时差 | 成功差及同时 95% 区间（百分点） |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    labels={}
    for n,r in d['contrasts'].items():
        a,b=r['coefficients']
        labels[n]=names[a]+' 减 '+names[b]
        c=r['clean']
        print(f"| {labels[n]} | {c['wins']:,} | {c['losses']:,} | {c['net']:+,} | {r['safety']['net']:+,} | {r['timeout']['net']:+,} | {delta(c)} |")
    print()
    print('成功差为正表示左侧更高，安全失败和纯超时差为负表示左侧更少。按库和任务分层，37,530 个初态槽配对重抽 5,000 次，五项使用同一个最大标准化绝对偏差的临界值。')
    for field,names in [('by_task','大齿轮 | 16 毫米插销 | 12 毫米插销 | 8 毫米插杆 | RJ45'),('by_bank','8741 | 2454000 | 2454100 | 2454200 | 2454300')]:
        print()
        print('| 成功局数差 | '+names+' |')
        print('|---|---:|---:|---:|---:|---:|')
        for n,r in d['contrasts'].items():
            print('| '+labels[n]+' | '+' | '.join(f'{x:+,}' for x in r['clean'][field])+' |')
    print()
    print('两份策略的八维标准差各自减半，实际标准差可不同。各策略沿用原卡序。原六档的选择、区间和留一库分数保持原样。补充区间不包括选择中点的影响、仿真复跑和重新训练的波动。')
    print()
    print('[补充方案](HALF_CN.md) · [逐项复算](half_report.py) · [配对汇总](halfResult78.json)')


def run(root):
    d=json.loads((root/'halfResult78.json').read_bytes())
    p=root/'noiseGrid78full.json'
    assert digest(root/FILE2)==PROOF==d['inputs'][FILE2.name]
    assert digest(p)==d['inputs'][p.name]
    render(d,json.loads(p.read_bytes()))


if __name__=='__main__':
    run(Path(sys.argv[1]))
