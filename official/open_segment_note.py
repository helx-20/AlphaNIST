"""Render the latest full-block slope summary, keeping the last shorter method intact."""
import json,sys
from pathlib import Path
import numpy as np
from open_segments import FIRST,METHODS,LEVEL,DIFF,views,groups

LABEL={'plain':'不分裂重采样','official':'官方 PPO','gap':'重采样减官方'}


def show(root,g,o):
    name=f'openSegments{g}p{o}o.json'
    r=json.loads((root/name).read_bytes())
    end=dict(zip(METHODS,[g,o],strict=True))
    assert r['ends']==end and r['bootstrap']==5000 and r['trials']==102400
    points={m:np.asarray([v['by_task'] for v in a]).T/204.8 for m,a in r['points'].items()}
    data=views(points,end)
    rows={(v['method'],v['end'],v['kind']):v for v in r['results']}
    assert len(data)==len(rows)==r['n']
    for k,q in data.items():
        assert abs(rows[k]['value']-q.mean())<1.e-12
        np.testing.assert_allclose(rows[k]['task'],q/5,atol=1.e-12)
    def entry(m,e,k):
        v=rows[m,e,k]
        a,b=v['joint']
        if k=='mean' and m!='gap':
            return f"{v['value']:.3f}%"
        return f"{v['value']:+.4f} [{a:+.4f}, {b:+.4f}]"
    print('# 开熵续训每千轮提升了多少\n')
    print('从第 69,000 轮起每八个实测点为一段，两组都沿用第 54,000 轮起点和固定五库。每个点五项任务等权，共 102,400 局。下表只纳入完整段。重采样始终指不分裂组。两组全程保持熵系数 0.006。')
    print('\n## 段内增速\n')
    print('八点斜率用带截距的直线拟合八个原始成功率，单位为百分点每千轮。四点差增速为后四点均值减前四点均值，再除以四。若重启的影响每四千轮固定重复，后一种算法可以抵消该影响。两组差值按同轮相减。')
    print('\n| 千轮 | 组别 | 八点均值或均值差 | 八点斜率 | 四点差增速 |')
    print('|---|---|---:|---:|---:|')
    stop=groups(end)
    for e in range(76,max(end.values())+1,8):
        for m,u in stop.items():
            if u>=e:
                print(f'| {e-7}–{e} | {LABEL[m]} | '+' | '.join(entry(m,e,k) for k in LEVEL)+' |')
    if max(end.values())>=84:
        print('\n## 和上一段比\n')
        print('均值差用百分点，其他列用百分点每千轮。跨段增速从上一段末四点到本段头四点，两组相减的一行直接比较这种变化。负的斜率变化表示拟合增速比上一段低。斜率、均值要分开看，段内变平时，整段仍可能高于上一段。')
        print('\n| 本段千轮 | 组别 | 均值差 | 斜率变化 | 四点差增速变化 | 跨段增速 |')
        print('|---|---|---:|---:|---:|---:|')
        for e in range(84,max(end.values())+1,8):
            for m,u in stop.items():
                if u>=e:
                    print(f'| {e-7}–{e} | {LABEL[m]} | '+' | '.join(entry(m,e,k) for k in DIFF)+' |')
        print('\n逐次验证了上一段的四点差增速、跨段增速与本段的四点差增速按 1/4、1/2、1/4 加权，等于八点均值差除以八。')
    print(f"\n同一初态槽在所有点和组中配对重抽 5,000 次。括号为本表 {r['n']} 项的同时 95% 区间，按每项重抽标准误缩放后取最大绝对偏差。均值差的单位为百分点。两组各自均值的区间和分任务贡献见[分项数据]({name})。")
    print('\n分段时已看过此前部分结果。这是对现有训练轨迹的描述。区间只反映测试初态差异，未计入检查点波动和重复训练差异，也未校正每次更新报告的多次查看。区间包含零不足以证明已经到达平台。')
    print('\n[逐局复算](open_segment_data.py) · [分段算法](open_segments.py) · [测试](test_open_segments.py)')


if __name__=='__main__':
    show(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
