"""Summarize within-host policy comparisons at the registered checkpoints."""
import json
from pathlib import Path
from hashlib import sha256

ARMS={'WW':'stickww','WM':'keepwm','RW':'stickrw','RM':'keeprm'}
METRICS={'success87':'87 千轮成功','success88':'88 千轮成功','success':'平均成功',
         'safety':'平均少安全失败','timeout':'平均少超时'}
COMPS={'WM_WW':'优先起点','RM_RW':'随机起点','pooled':'等权平均','interaction':'优先起点减随机起点'}


def check(folder):
    def get(f):
        return json.loads((folder/f).read_bytes())
    d=get('centerPathAll118.json')
    assert d['family']==20 and d['trials']==102400 and d['slots']==37530
    assert d['seed']==118864 and d['reps']==5000
    assert d['arms']==list(ARMS) and d['ages']==[87,88]
    for i,a in enumerate(d['ages']):
        f=f'centerPath{a}.json'
        assert d['files'][f]==sha256((folder/f).read_bytes()).hexdigest()
        doc=get(f)
        for j,(m,t) in enumerate(ARMS.items()):
            k=doc['codes'][m]
            z=doc['training'][k]
            e=get(t.capitalize()+'GrowplainS82U2000.json')
            assert e['method']==t and e['updates']==2000 and not e['solver_faults']
            assert e['age']==88000 and e['total']['steps']==2097152000
            assert z['parent']==e['parent'] and z['code']==e['code'] and z['dataset']==t
            if i==1:
                assert z['sha']==e['model']['sha']
            n=d['counts'][i][j]
            assert sum(n)==102400
            assert n==[sum(doc['totals'][k][p]) for p in ('by_task','safety','timeout')]
    return d


def show(x):
    v=x['pp']
    ab=x['joint']
    return f'{v:+.4f} ['+(', '.join(f'{p:+.4f}' for p in ab) if ab else '不可估')+']'


def write(d):
    print('# 在两种训练起点上检验保留全池优势均值的选片方式')
    print()
    main=d['items']['success_WM_WW']
    decision='两种起点均确认提高。' if d['both'] else ('确认优先起点有提高，随机起点未能确认。' if d['main'] else
             ('优先起点的成功率下降。' if main['direction']=='negative' else '优先起点没有确认提升。'))
    print('**'+decision+'** 以已优先选片两千轮的模型为起点，后两千轮改用保均值抽样，'
          '两点平均成功率较继续优先选片变化 '+show(main)+' 个百分点。'
          '从先前随机选片的模型出发，相同改动的差为 '+show(d['items']['success_RM_RW'])+' 个百分点。')
    print()
    print('按照[事先约定的条件](CENTER_TRAIN_CN.md)，[冻结试验](CENTER_RESULT_CN.md)通过后才实训。'
          '每行对照都从同一 86 千轮父模型恢复，选片的概率不同，其他训练与评测设置保持原样。'
          '每组先独立短测 36 轮，再重新从父模型训练 2,000 轮。训练用新增八卡机。五库都在原评测机用模型自身的动作噪声。')
    print()
    print('## 每组成功率与剩余失败')
    print()
    print('| 轮次（千） | 前两千轮 | 后两千轮 | 成功 | 成功率 | 安全失败 | 纯超时 |')
    print('|---:|---|---|---:|---:|---:|---:|')
    def label(c):
        return {'W':'优先','R':'随机','M':'保均值'}[c]
    for age,rows in zip(d['ages'],d['counts'],strict=True):
        for m,out in zip(ARMS,rows,strict=True):
            a,s,t=out
            print(f'| {age} | {label(m[0])} | [{label(m[1])}]({ARMS[m].capitalize()}GrowplainS82U2000.json) | {a:,} | {a/1024:.4f}% | {s:,} | {t:,} |')
    print()
    misses=min(102400-z[0] for rows in d['counts'] for z in rows)
    print(f'每个模型每点共测 102,400 局。失败最少的一点有 {misses:,} 局失败。达到 99.9% 需不超过 102 局失败，'
          '并用独立初态确认。最高点仅供描述。')
    print()
    print('## 怎样改变了结局')
    print()
    print('比较保均值减继续优先。按每个初态和试次配对，只计算成败互转。')
    print()
    print('| 轮次（千） | 起点 | 由败转胜 | 由胜转败 | 净增成功 |')
    print('|---:|---|---:|---:|---:|')
    for a in d['ages']:
        for k in ('WM_WW','RM_RW'):
            x,y=d['wins'][str(a)+'_'+k]
            print(f'| {a} | {COMPS[k]} | {x:,} | {y:,} | {x-y:+,} |')
    print()
    print('## 全部 20 项配对比较')
    print()
    print('数字是百分点，正数表示改善。最后一行比较两个起点各自的差，正数表示从优先起点改用保均值时提升更大。')
    print()
    print('| 起点 | '+' | '.join(METRICS.values())+' |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,name in COMPS.items():
        print('| '+name+' | '+' | '.join(show(d['items'][p+'_'+k]) for p in METRICS)+' |')
    print()
    print('在各库各任务内对 37,530 个初态做 5,000 次有放回重抽，种子 118864。'
          '同一初态全部道次、组别与轮次共享抽签。方括号是 95% 同时区间。'
          '两个起点共享更早的训练经历，区间只涵盖初态波动，不能推断其他训练种子或长期效果。'
          '[87 千轮](centerPath87.json) · [88 千轮](centerPath88.json) · [逐项估计](centerPathAll118.json) · [复算脚本](center_path_stats.py)')


if __name__=='__main__':
    write(check(Path(__file__).resolve().parent))
