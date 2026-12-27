"""Human-readable diagnostic from the locked panel, not a new score."""
from pathlib import Path
import json,sys
import numpy as np
from action_terminal import TERMS,TAGS,FLAGS,digest,summarize,GUARD,EVAL


def render(root,age,group):
    assert 73<=age<=80 and group in (89,93)
    stem='focus' if group==89 else 'aim'
    name=f'{stem}Terminal{age}.json'
    file=root/name
    d=json.loads(file.read_bytes())
    assert (d['age'],d['group'])==(age,group)
    assert d['code']==digest(root/'action_terminal.py') and d['guard']==GUARD and d['eval_code']==EVAL
    assert d['files']=={f'{stem}Point{age}.json':digest(root/f'{stem}Point{age}.json')}
    assert (tuple(d['tags']),tuple(d['terms']),tuple(d['bits']))==(TAGS,TERMS,FLAGS)
    assert d['columns']==['completed','clean','safety','timeout','steps']
    if group==89:
        names=['focusbase','focuspair','focusmean','riskmean']
        titles=['E 只换选源','F 加两路成败差','G 加动作建议','H 风险选源加动作建议']
    else:
        names=['aimzero','aimstep','rayzero','raystep']
        titles=['I 全维零目标','J 全维动作目标','K 单方向零目标','L 单方向动作目标']
    assert set(names)==set(d['results'])
    rows=[]
    for arm,title in zip(names,titles,strict=True):
        r=d['results'][arm]
        x,y,z=[np.asarray(r[key],dtype=np.int64) for key in ('training','short','test')]
        rates=summarize(x,y,z)
        for k,v in rates.items():
            np.testing.assert_allclose(r['rates'][k],v,rtol=1e-12)
        assert z[:,0].sum()==20480 and (z[:,2]>=y[:,2]).all()
        assert z[:,2].sum()<=sum(r['flags'][:3]) and z[:,3].sum()<=r['flags'][-1]
        rows.append((title,r,x,y,z,rates))
    out=[f'# 第 {age},000 轮，RJ45 在训练与评测中怎样结束','']
    hits=[t[0].split()[0] for t in rows if t[-1]['min_train_safety']>t[-1]['max_short_safety']]
    if hits:
        out+=['、'.join(hits)+' 各组中，训练里七类初态中安全失败率最低的一类，仍高于五库事后截到 350 步时最高的一类。保持类内实测率不变，任意重配七类的占比都对不齐。这还不能排除同一类里的初态、策略或执行设置有差别。','']
    out+=['## 安全失败率','',
          '| 组别 | 训练原记录 | 训练按测试占比重算 | 五库截到 350 步 | 五库原始 375 步 | 训练最低一类 | 五库 350 步最高一类 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    def pct(x):
        return f'{100*x:.3f}%'
    for t,_,x,y,z,a in rows:
        val=[a[k][1] for k in ('training','at_test_mix','short','test')]+[a['min_train_safety'],a['max_short_safety']]
        out.append('| '+t+' | '+' | '.join(map(pct,val))+' |')
    out+=['',f'训练取第 {age*1000-99:,}–{age*1000:,} 轮的完成记录，包括分裂后的终止，未按重要性权重调整。逐类计算安全失败数除以完成数，再按五库对应类别的局数占比求平均。只改变占比这一项。未替换类内具体初态，也未把训练过程中变化的策略冻结。','',
          '训练配置为 14 秒，五库为 15 秒，每步 0.04 秒。对相同的五库记录保留第 350 步及以前的结局，之后才结束的一律改计为纯超时。这样改记只会让安全失败数持平或下降，不等于把模拟器期限改短重新运行。','',
          '## 终止核对','',
          '| 组别 | 训练完成数 | 训练安全成功 | 训练纯超时 | 五库安全成功 | 五库安全失败 | 五库纯超时 | 五库平均步数 | 截短后安全失败 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for t,_,x,y,z,a in rows:
        out.append(f'| {t} | {x[:,0].sum():,} | {pct(a["training"][0])} | {pct(a["training"][2])} | {z[:,1].sum():,} | {z[:,2].sum():,} | {z[:,3].sum():,} | {a["test"][3]:.2f} | {y[:,2].sum():,} |')
    out+=['','每组五库 RJ45 共 20,480 局。七项终止检查在两边都启用，未剔除求解故障。异常、接触力超限或越界优先计为安全失败，其余有成功标志的计为安全成功。剩下的记录逐局核到有超时标志，且走满 375 步。训练日志没有额外的七关节指令限幅，五库按 0.9 限幅。仅凭这张表无法确定限幅的作用。','',
          '## 七类初态','',
          '各格依次列训练完成数与安全失败率、五库局数与截到 350 步的安全失败率。','',
          '| 初态 | '+' | '.join(t[0] for t in rows)+' |','|---|---:|---:|---:|---:|']
    for i,tag in enumerate(TAGS):
        cells=[f'{x[i,0]:,} · {pct(x[i,2]/x[i,0])} / {y[i,0]:,} · {pct(y[i,2]/y[i,0])}' for _,_,x,y,_,_ in rows]
        out.append(f'| `{tag}` | '+' | '.join(cells)+' |')
    out+=['',f'[汇总与输入摘要]({name}) · [原五库成绩]({stem}Point{age}.json) · [核对脚本](action_terminal.py)','']
    return '\n'.join(out)


if __name__=='__main__':
    print(render(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])).rstrip())
