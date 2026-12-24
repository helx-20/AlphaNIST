"""Summarize paired endpoint changes, without assigning them to entropy alone."""
from pathlib import Path
import json
import sys
from fixed_five import STAMP,TASKS
from grow_endpoints import pairs
from grow_band_note import unit,ci,cases
from state_risk import digest

METHOD={'growplain':'不分裂','growtree':'加分裂'}


def check(root,d):
    assert d['manifest']==STAMP and d['trials']==102400 and d['slots']==37530 and d['tasks']==list(TASKS)
    assert d['bootstrap']==5000 and d['steps']==1572864000
    assert list(d['changes'])==[label for label,*_ in pairs()]
    for f in ('grow64.json','grow65.json'):
        assert d['sources'][f]==digest(root/f)
    for i,(k,_,a,b) in enumerate(pairs()):
        v=d['changes'][k]
        assert v['after']==a and v['before']==b
        assert d['counts'][a]-d['counts'][b]==v['net']==v['won']-v['lost']==-v['safety']-v['timeout']
        assert sum(v['tasks'])==sum(v['banks'])==v['net'] and abs(v['net']/1024-v['pp'])<1e-10
        assert set(v['joint'])==({'2','6'} if i<2 else {'6'})
        for n,x in v['joint'].items():
            r=d['radius'][n]
            assert x==[v['pp']-r,v['pp']+r]


def render(root):
    d=json.loads((root/'growEndpoints65.json').read_bytes())
    check(root,d)
    print('# 同样关熵收尾，延长 6,000 轮有多少变化？\n')
    print('比较每条方法自己的两个终点。两条路径从同一个 58,000 轮检查点分开。原训练直接关熵 1,000 轮。'
          '延长版重启仿真，再开熵 6,000 轮，最后也关熵 1,000 轮。每组多用 1,572,864,000 个仿真步。'
          '差值包含训练长度、仿真重启和新增的三次风险更新。\n')
    print('| 方法 | 原 59,000 | 延长至 65,000 | 成功局增减 | 差值，百分点 | 单项 95% 区间 | 两项同时 95% 区间 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,name in METHOD.items():
        c=d['changes']['closed_'+k]
        s=[d['counts'][c[t]]/1024 for t in ('before','after')]
        print(f"| {name} | {s[0]:.3f}% | {s[1]:.3f}% | {cases(c['net'])} | {unit(c['pp'])} | {ci(c['individual'])} | {ci(c['joint']['2'])} |")
    print('\n## 分阶段看成功变化来自哪些结局\n')
    print('“赢”为同一评测位置由失败变成功，“输”为成功变失败。安全失败与纯超时列为后减前。'
          '三组比较的参照不同，开熵和收尾两段之和是 65,000 相对 58,000 的变化。\n')
    print('| 比较 | 方法 | 赢 | 输 | 成功 | 安全失败 | 纯超时 | 六项同时 95% 区间，百分点 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for stage,title in [('closed','65,000 减原 59,000'),('open','64,000 减 58,000'),('last','65,000 减 64,000')]:
        for k,name in METHOD.items():
            v=d['changes'][stage+'_'+k]
            print(f"| {title} | {name} | {v['won']:,} | {v['lost']:,} | "+
                  ' | '.join(cases(v[n]) for n in ('net','safety','timeout'))+f" | {ci(v['joint']['6'])} |")
    print('\n每组仅一条训练轨迹。固定五库共 102,400 局，五任务等权。按表和任务分层，以 37,530 个初态槽为单位配对重抽 5,000 次。'
          '同时区间的半宽取同组各差值中最大绝对重抽偏差的 95% 分位数。上表覆盖两条方法的关熵终点变化，下表一起覆盖六项。'
          '这项补充分析在看到开熵曲线之后确定。评测库已重复使用，区间未包含重新训练的不确定性。\n')
    print('[全程曲线](GROW_EVAL_CN.md) · [配对摘要](growEndpoints65.json) · [复算](grow_endpoints.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
