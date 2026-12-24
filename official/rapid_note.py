"""Read the two declared landmarks, with 73k retained as a pre-exposure comparison."""
import json
from pathlib import Path
import sys

from fixed_five import verify
from grow_progress import same
from rapid_report import validate,regular,plan,key,digest,AGES


def read(p,a):
    d=json.loads((p/f'rapidPair{a}.json').read_bytes())
    verify(d)
    assert d['machine']=='original' and d['start']==72 and d['at']==1000*a
    assert d['group']=='rapid' and d['bootstrap']==5000 and d['order']==plan(a)[0]
    rules=validate(a,d['training'])
    files={}
    for age in AGES:
        if age>a:
            continue
        f=p/f'steady76plain{age}.json'
        same(d,json.loads(f.read_bytes()),[regular(age)])
        files[f.name]=digest(f)
    if a==76:
        earlier=read(p,73)
        same(d,earlier,[key(73),regular(73)])
        assert earlier['first_rollout']==d['first_rollout']
        assert earlier['pairs']['clean']['before']['net']==d['pairs']['clean']['before']['net']
        files['rapidPair73.json']=digest(p/'rapidPair73.json')
    assert d['inputs']==files
    for m in d['order']:
        c=d['counts'][m]
        assert c['clean']==102400-c['safety']-c['timeout']==d['totals'][m]['success']
        assert d['totals'][m]['sha']==d['training'][m]['sha']
    for kind,rows in d['pairs'].items():
        assert rules=={k:v['coefficients'] for k,v in rows.items()}
        for k,r in rows.items():
            net=sum(v*d['counts'][m][kind] for m,v in rules[k].items())
            assert net==r['net']==sum(r['by_task'])==sum(r['by_bank'])
            assert abs(r['macro']['pp']-net/1024)<1.e-10
            if kind=='clean':
                assert r['by_task']==[sum(v*d['totals'][m]['by_task'][j] for m,v in rules[k].items()) for j in range(5)]
    return d


def render(d):
    a=d['at']//1000
    assert a in AGES
    rows=d['pairs']['clean']
    if a==73:
        lead='第 73,000 轮策略还未使用额外更新的风险表。本次只记录两条训练在此之前已有的差距。'
    else:
        gain=rows['endpoint']['net']
        delta='成功局数相同' if gain==0 else ('多' if gain>0 else '少')+f'成功 {abs(gain):,} 局'
        lead=f"第 76,000 轮，每千轮更新相对每两千轮更新{delta}。两组差距与 73,000 轮相比变化 {rows['shift']['net']:+,} 局。"
    out=['# 继续开熵时，千轮更新和两千轮更新的差别','',lead,'',
         '两条训练从同一份 72,000 轮策略、风险模型和开局概率表出发，熵系数均为 0.006。补测组在 73,000 轮额外更新一次，首批受影响的开局出现在第 73,001 轮。按新的实验安排，补测组在核验 74,000 轮检查点和风险表后停止（最后完成 74,055 轮），释放两张卡用于[分裂方差诊断](FORK_VARIANCE_CN.md)。未执行 75,000 轮的额外更新，也没有 76,000 轮的配对终点。保留[原比较方案](RAPID_CN.md)，本页不能判断哪种更新频率更好。','',
         '| 轮次 | 每千轮更新 | 每两千轮更新 | 成功局数差 | 安全失败增减 | 纯超时增减 |',
         '|---:|---:|---:|---:|---:|---:|']
    for b,k in [(73,'before'),(76,'endpoint')]:
        if b>a:
            continue
        values=[d['counts'][m]['clean'] for m in [key(b),regular(b)]]
        s,t=(d['pairs'][x][k]['net'] for x in ['safety','timeout'])
        net=rows[k]['net']
        assert net==values[0]-values[1] and net+s+t==0
        out.append(f"| [{b*1000:,}](rapidPair{b}.json) | {values[0]:,} / {values[0]/1024:.3f}% | {values[1]:,} / {values[1]/1024:.3f}% | {net:+,} | {s:+,} | {t:+,} |")
    out.extend(['','## 同一批初态的配对比较','',
            '平均差和区间的单位为百分点，各任务为成功局数之差。差值均为每千轮更新减每两千轮更新。','',
            '| 比较 | 平均差 | 单项 95% 区间 | 大齿轮 | 16 mm 插销 | 12 mm 插销 | 8 mm 插杆 | RJ45 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for k,title in [('before','73,000 轮'),('endpoint','76,000 轮'),('shift','组间差的变化')]:
        if k in rows:
            r=rows[k]
            lo,hi=r['macro']['interval']
            out.append(f"| {title} | {r['macro']['pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "+' | '.join(f'{v:+,}' for v in r['by_task'])+' |')
    out.extend(['','## 同一起点的核对','',
            '每卡首批 4,096 个开局的抽样随机数、槽号、权重均逐项核对。初始观测和首个动作按整批摘要比较。后两列统计首次更新前的 32 次动作采样。','',
            '| 随机种子 | 初始观测相同 | 首次采样前状态相同 | 首个动作相同 | 采样前状态相同次数 | 采样后状态相同次数 |',
            '|---:|---|---|---|---:|---:|'])
    assert [x['seed'] for x in d['first_rollout']]==[74,75]
    for r in d['first_rollout']:
        assert all(r[k] for k in ('uniform','slots','weights'))
        yn=['是' if r[k] else '否' for k in ('initial','first_rng','first_action')]
        out.append(f"| {r['seed']} | "+' | '.join(yn)+f" | {r['before']} / 32 | {r['after']} / 32 |")
    out.extend(['','每个模型用同一五库评测 102,400 局，五任务等权。按表和任务分层，37,530 个初态槽配对重抽 5,000 次。区间不含训练随机性。更新后的轨迹、训练数据和模型都会改变，减去第 73,000 轮的差距不等于排除了这些影响。','',
                '[评测来源](rapid_source.py) · [逐局比较](rapid_report.py) · [边界测试](test_rapid_report.py)'])
    return '\n'.join(out)


if __name__=='__main__':
    print(render(read(Path(sys.argv[1]),int(sys.argv[2]))))
