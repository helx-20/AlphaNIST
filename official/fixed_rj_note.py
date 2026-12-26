"""Check the secondary result against all relevant primary counts."""
from pathlib import Path
import json,sys
from hashlib import sha256
from fixed_rj import check,verify

TEXT={'behind':'RJ45 仍有落后','ahead':'RJ45 的差异反向，分裂组领先','undefined':'重抽退化，不判方向','unresolved':'RJ45 的差异未分出方向'}

def note(root):
    f=root/'fixedFull80.json'
    d=json.loads((root/'fixedRJ80.json').read_bytes())
    assert d['source']==sha256(f.read_bytes()).hexdigest()
    base=json.loads(f.read_bytes())
    verify(base)
    z=check(d,base)
    q=d['estimate']
    ci=q['interval']
    band=f"单项 95% 区间 [{ci[0]:+.4f}, {ci[1]:+.4f}]。" if ci else ""
    print('# 固定抽样表上的 RJ45 对照\n')
    print(f"**{TEXT[q['direction']]}。** 八点平均差为 {q['pp']:+.4f} 个百分点。{band}\n")
    print('两条线从同一个 72,000 轮策略开训，初态抽样概率固定且相同。比较分裂减不分裂。'
          '只用 RJ45 八点平均检查方向，不从单点或失败类型选结论。主指标仍是五项等权成功率。\n')
    print('|千轮|分裂成功数|不分裂成功数|成功差|安全失败差|纯超时差|')
    print('|---|---:|---:|---:|---:|---:|')
    for age,row in zip([*d['epochs'],'合计'],[*z,z.sum(0)],strict=True):
        a,b=row
        print(f'|{age}|{a[0]:,}|{b[0]:,}|'+''.join(f'{n:+,}|' for n in a-b))
    print('\n各点每组 20,480 局，同一初态槽的多局与八点结果一起重抽。复用五项主表重抽的 RJ45 部分，'
          '7,651 个槽，5,000 次，每次用抽中的实际局数作分母。表内三类净差相加为零。'
          '该检查在查看过动态风险表的数据后、启动固定表训练前指定，区间没有覆盖训练波动或筛选偏差。'
          '两次实验共用起点和五库，不能据此认定独立复现。\n')
    print('[事前约定](FIXED_RJ45_CN.md) · [五项主结果](FIXED_RESULT_CN.md) · [原始计数](fixedRJ80.json) · [计算](fixed_rj.py)')

if __name__=='__main__':
    note(Path(sys.argv[1]))
