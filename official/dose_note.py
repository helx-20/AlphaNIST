"""Check, then render the predeclared changes in the two endpoint gaps."""
from pathlib import Path
import json,sys
from dose_report import design,CELLS,PAIRS,TYPES,MULT,CARDS,TASKS,digest,verify


NAMES={'z76r76':'双卡不分裂 76 千轮','z76r80':'双卡不分裂 80 千轮',
       'z76p76':'双卡分裂 76 千轮','z76p80':'双卡分裂 80 千轮','z76q76':'四卡不分裂 76 千轮'}
TESTS={'split76':'第 76 千轮分裂减不分裂','split80':'第 80 千轮分裂减不分裂',
       'change':'分裂优势变化（80 千轮减 76 千轮）',
       'quad_updates':'同轮数，四卡减双卡','quad_steps':'等步数，四卡减双卡'}
LABELS={'clean':'成功','safety':'安全失败','timeout':'纯超时'}


def audit(d,root):
    assert d['devices']==CARDS and d['multiplier']==MULT==.6
    assert d['stages']==['base','quad','last'] and tuple(d['tasks'])==TASKS
    assert d['family']==15 and d['draws']==5000 and d['seed']==7341
    assert d['trials']==102400 and d['slots']==37530
    assert set(d['totals'])==set(CELLS)|set(CELLS.values())
    assert set(TESTS)==set(PAIRS) and set(NAMES)==set(CELLS)
    verify(d)
    for file,sha in d['inputs'].items():
        assert Path(file).name==file and digest(root/file)==sha
    for key,w in design().items():
        row=d['contrasts'][key]
        assert row['coefficients']==w
        for tp in TYPES[:3]:
            field='by_task' if tp=='clean' else tp
            tasks=[sum(a*d['totals'][name][field][j] for name,a in w.items()) for j in range(5)]
            banks=[sum(a*sum(v['models'][name][field]) for name,a in w.items()) for v in d['records']]
            t=row[tp]
            assert tasks==t['by_task'] and t['net']==sum(tasks)==sum(banks) and t['by_bank']==banks
            v=t['net']/1024
            half=t['se']*d['critical'][tp]
            assert abs(v-t['pp'])<1.e-9 and half>0
            assert all(abs(x-y)<1.e-9 for x,y in zip(t['joint'],[v-half,v+half],strict=True))
        for j in range(5):
            assert sum(row[k]['by_task'][j] for k in TYPES[:3])==0
            assert sum(row[k]['by_bank'][j] for k in TYPES[:3])==0


def val(x):
    a,b=x['joint']
    return f"{x['pp']:+.4f} [{a:+.4f}, {b:+.4f}]"


def render(root):
    d=json.loads((root/'doseResult76.json').read_bytes())
    audit(d,root)
    t=d['totals']
    rows=d['contrasts']
    print('# 减小推理噪声对分裂和大批量训练结果的影响')
    print()
    z=rows['change_delta']['clean']
    conclusion='增幅更大' if z['joint'][0]>0 else '增幅更小' if z['joint'][1]<0 else '未看出两种倍率下的变化有明确差异'
    print('**第 76 至 80 千轮，分裂相对不分裂的成功率差在原噪声下变化了 '
          f"{rows['change_native']['clean']['pp']:+.4f} 个百分点，在 0.6 倍下变化了 "
          f"{rows['change_small']['clean']['pp']:+.4f} 个百分点。** 两者相减（0.6 倍减原噪声）为 {val(z)} 个百分点，{conclusion}。")
    print()
    print('## 五个模型的实测结果')
    print()
    print('| 模型 | 原成功率 | 0.6 倍成功率 | 净增成功 | 安全失败数（原 → 0.6 倍） | 纯超时数（原 → 0.6 倍） |')
    print('|---|---:|---:|---:|---:|---:|')
    for code,title in NAMES.items():
        a,b=t[CELLS[code]],t[code]
        print(f"| {title} | {a['success']/1024:.3f}% | {b['success']/1024:.3f}% | {b['success']-a['success']:+,} | "
              f"{sum(a['safety']):,} → {sum(b['safety']):,} | {sum(a['timeout']):,} → {sum(b['timeout']):,} |")
    print()
    print('每个模型按[事先固定的倍率](DOSE_CN.md)缩放各自的八维动作标准差。动作均值在 9,600 个存档输入上核对一致。两份模型实际执行的噪声仍可能不同。没有额外优化或关熵。')
    print()
    print('四卡和双卡组从同一个 72 千轮模型出发。四卡 76 千轮对双卡 76 千轮时仿真步数为两倍，对双卡 80 千轮时仿真步数相等，优化轮数仅为一半。两条双卡线各自从 76 千轮恢复，起点已有差异。')
    for tp,name in LABELS.items():
        print()
        print(f'## {name}率差和同时 95% 区间（百分点）')
        print()
        print('| 比较 | 原噪声 | 0.6 倍 | 0.6 倍减原噪声 |')
        print('|---|---:|---:|---:|')
        for k,title in TESTS.items():
            print('| '+title+' | '+' | '.join(val(rows[k+'_'+m][tp]) for m in ('native','small','delta'))+' |')
    print()
    print('## 推理倍率对成功局数差的影响')
    print()
    print('| 0.6 倍减原噪声 | 大齿轮 | 16 毫米插销 | 12 毫米插销 | 8 毫米插杆 | RJ45 | 合计 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for k,title in TESTS.items():
        z=rows[k+'_delta']['clean']
        print('| '+title+' | '+' | '.join(f'{v:+,}' for v in [*z['by_task'],z['net']])+' |')
    print()
    print('同一批五库 102,400 局，按表和任务分层，对 37,530 个初态槽配对重抽 5,000 次。十个评测结果共享抽取。每张区间表的 15 项共用标准化偏差绝对值最大值的 95% 分位。只反映测试初态差异，不包含重新训练与仿真复跑波动。五库重复用于开发，端点变化不能代表中间走势。')
    print()
    print('[五库汇总](doseResult76.json) · [复算程序](dose_report.py) · [测试](test_dose_report.py) · [原噪声续训](PRICE_EXTEND_CN.md) · [等步数分析](QUAD_EQUAL_CN.md)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
