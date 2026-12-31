"""Write absolute event counts and the predeclared paired comparison."""
import json
from pathlib import Path
import sys
from command_review import digest,CAPTURE,MODEL,BOOT,LIB
from command_stats import WINDOWS,SEED,CHECKS


def report(a):
    r=a['result']
    views=r['windows']
    assert r['n']==102400 and r['family']==15
    assert r['meta']['units']==37530 and r['meta']['seed']==SEED and r['meta']['count']==10000
    assert sum(views[k]['n'] for k in ['all','not_force'])==204800
    stat=r['items']
    def cell(k,v,signed=False):
        x=stat[k+'_'+v]
        mu=x['point']
        z=f'{mu:+.2f}' if signed else f'{mu:.2f}'
        if x['interval'] is None:
            return z+'（零标准误）'
        lo,hi=x['interval']
        return z+(f' [{lo:+.2f}, {hi:+.2f}]' if signed else f' [{lo:.2f}, {hi:.2f}]')
    d=stat['all_exact_delta']['interval']
    lead='固定指令更容易在原时点复现超力' if d and d[0]>0 else ('固定指令使原时点超力更难复现' if d and d[1]<0 else '未分清固定指令和照常反馈哪一种更容易复现原时点的超力')
    v=views['all']
    assert all(v[k][1]==round(stat['all_exact_'+k]['point']*.01*v['n']) for k in 'CO')
    out=['# 固定整串动作，原来的超力还能重复多少', '',
         f"**{lead}。** 参照中有 {v['n']:,} 次超力，照常反馈有 {v['C'][1]:,} 次在原步号再次超力，固定指令有 {v['O'][1]:,} 次。两者的复现率差为 {cell('all_exact','delta',True)} 个百分点。固定指令下仍有 {v['n']-sum(v['O'][:2]):,} 次到原步号为止没再看到超力，其中 {v['O'][-1]:,} 次仍在执行。",'',
         '参照是[时钟核对](CLOCK_FULL_RESULT_CN.md)的原设置两遍。每遍五个库 102,400 次，采用十万轮模型、六成推理噪声、0.9 倍限幅。每个参照各配两遍重试，一遍照常按新观测产生动作（C），一遍沿用原来实际执行的动作（O）。仍只看 40 毫秒末超过 50 牛的事件。原参照和重试都只看首次终止。','','## 复现率与新增率','',
         'T 是原局结束步。前两行只认第 T 步恰好再次超力。第三、四行把提前超力也算上。最后一行是原来从未超力的局在原步号以内出现新超力的比例。百分比与百分点差都附同时 95% 区间。','',
         '| 参照及重试事件 | 参照次数 | 反馈 C（%） | 固定 O（%） | O 减 C（百分点） |',
         '|---|---:|---|---|---|']
    for key,label in zip(CHECKS,['全部，恰在原步','第 9 步起，恰在原步','全部，到原步为止','第 9 步起，到原步为止','原未超力，新增'],strict=True):
        k='_'.join(key)
        out.append(f"| {label} | {views[key[0]]['n']:,} | {cell(k,'C')} | {cell(k,'O')} | {cell(k,'delta',True)} |")
    out+=['','## 到原时点为止发生了什么','','每行五类互斥，列的是次数。仍在执行的局保持未决。','',
          '| 原超力时点 | 重试 | 提前超力 | 原步超力 | 成功 | 其他失败 | 未决 |','|---|---|---:|---:|---:|---:|---:|']
    for k,l in zip(WINDOWS[:5],['全部','首步','2–8 步','9–32 步','33 步起'],strict=True):
        for m,name in zip('CO',['反馈','固定'],strict=True):
            y=views[k][m]
            assert sum(y)==views[k]['n']
            out.append(f"| {l} | {name} | "+' | '.join(map(str,y))+' |')
    matrix=v['table']
    assert sum(sum(row) for row in matrix)==v['n']
    both=matrix[1][1]
    out+=['',f"原步号同时重现 {both} 次，仅固定指令时重现 {v['O'][1]-both} 次，仅照常反馈时重现 {v['C'][1]-both} 次，两种都没在原步号重现 {v['n']-v['O'][1]-v['C'][1]+both} 次。",'','## 指令与统计核对','']
    old=a['counts']['o']
    cur=a['counts']['c']
    assert not old['changed'] and old['same_on_force']==v['n']
    out.extend([f"固定指令重放时，双方仍在执行的 {old['common']:,} 步逐行核对，八维输入与原记录完全一致。照常反馈时，{cur['common']:,} 步中有 {cur['changed']:,} 步至少一维改变，首动作输入变化 {cur['first_actor']:,} 次。两遍参照的超力来自 {v['units']:,} 个不同库内初态。",
        '',f"按[事先方案](COMMAND_PLAN_CN.md)将每个初态的重复试次与两遍参照合并。五库各五任务分层，共 37,530 个初态。15 项共用 10,000 次随机正负号重抽，临界值 {r['meta']['critical']:.5f}。零标准误只作记录。区间反映初态差异。",
        '','固定的是传给环境的高层指令。姿态、控制器的内部输出和接触过程仍可能变化，照常反馈也可能纠正已经发生的偏离。两种重跑的差不能直接解释成模型责任或传感器错误。这里没有用固定动作计算策略成功率，也没有改变训练或正式测试。',
        '','[数据](commandFull120.json) · [回读](command_review.py) · [计算](command_stats.py)'])
    return '\n'.join(out)


def main(root):
    a=json.loads((root/'commandFull120.json').read_bytes())
    assert a['collector']==CAPTURE and a['model']==MODEL and a['lib']==LIB and a['boot']==BOOT
    assert a['review']==digest(root/'command_review.py') and a['source']==digest(root/'clockFull120.json')
    assert len(a['records'])==10 and len(a['batches'])==80
    print(report(a))


if __name__=='__main__':
    main(Path(sys.argv[1]))
