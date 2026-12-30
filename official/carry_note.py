"""Show both switch directions with the exact within-stratum reference and the full bookkeeping."""
from pathlib import Path
import json,sys,hashlib,numpy as np


def ci(x):
    a,b=x['joint']
    return f"{x['wins_per_window']:+.2f} [{a:+.2f}, {b:+.2f}]"


def render(folder):
    d=json.loads((folder/'carryResult97.json').read_bytes())
    p=folder/'nineLong97.json'
    assert d['source']==hashlib.sha256(p.read_bytes()).hexdigest()
    orig=json.loads(p.read_bytes())
    assert d['tasks']==['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']
    assert d['family']==16 and d['trials']==102400 and d['slots']==37530
    assert d['labels']==['other_left','other_right','tie','single']
    assert d['ages']==[89,90,91,92,97,98,99,100]
    tab=np.asarray(d['by_task'])
    assert tab.shape==(5,4,4,4) and (tab[:,:,3,0].sum(0)==8383).all()
    assert (tab[:,:,:,0].sum(2)==20480).all() and (tab[:,:,:,0]>=tab[:,:,:,1]).all()
    pairs=d['pairs']
    rows=[]
    result=[]
    for j,(l,r) in enumerate(pairs):
        k=l+'_'+r
        raw=tab[:,j].sum(0)
        inc=raw[:,2]-raw[:,3]
        ref=orig['means']['last']
        delta=int(inc.sum())
        assert abs((ref[l]-ref[r])*1024-delta/4)<1.e-6
        summary=[]
        for i,(suffix,to) in enumerate([('to_left',r+' → '+l),('to_right',l+' → '+r)]):
            name=k+'_'+suffix+'_'
            a,b=(d['items'][name+x] for x in ('switch','excess'))
            assert abs(a['wins_per_window']-(-1)**i*inc[i]/4)<1.e-6
            val=a['wins_per_window']-b['wins_per_window']
            summary.append(b['joint'][0]>0)
            rows.append(f"|{to}|{raw[i,0]:,}|{ci(a)}|{val:+.2f}|{ci(b)}|")
        assert all(summary)==d['both'][k]
        if all(summary):
            result.append(l+' 和 '+r)
    print('# 同一初态上的训练优势能否延续到后四点')
    if result:
        print('\n**按登记的两方向标准，'+ '、'.join(result)+' 通过。** 在这些比较中，两个方向的改选都超过了同任务、同库和相同重复次数内打乱初态的参照。')
    else:
        print('\n**四对方案里，没有一对能确认早期可同时挑出两边各自擅长的初态。** 单向命中与整体更强的方案应分开看，未检出双向差异仍可能有较小的互补。')
    print('\n检查的是一个离线问题。某个起点早期由一组做得好，换另一条试次、再往后训练八千轮，这一组是否还有优势？对第 89–92 千轮的每个试次，先拿掉它在四个点的全部记录，按同起点其他试次的成功总数决定谁领先。再回到这个试次，看第 97–100 千轮的结果。没有其他试次或打平时保持默认组。')
    print('\nA 是按上次结果改变重开时点，DR 和 F 分别固定提前八步和四步，三者都给有过成败两种结果的初态加七倍份额。MR 和 CR 都固定提前八步、加一倍份额，CR 在分配额外份数时将超力失败计三倍。')
    print('\n## 单看初态能多解释多少')
    print('\n以 DR → A 为例，默认用 DR，只有同起点其他试次在早期更支持 A 才改选 A。改选后的净增相对整批默认组计算，每点按 102,400 局列出，括号内是 16 项同时 95% 区间。打乱后仍会保留任务难度和方法的总体强弱。')
    print('\n|改选方向|改选试次|每点净增|打乱期望|超出打乱|\n|---|---|---|---|---|')
    print('\n'.join(rows))
    inc=d['items']['A_CR_to_left_excess']
    left=d['items']['A_CR_to_left_switch']
    rev=d['items']['A_CR_to_right_switch']
    assert inc['direction']=='positive' and rev['direction']=='unresolved'
    assert tab[:,3,0,0].sum()==5199 and abs(rev['wins_per_window']-7.5)<1e-7
    print(f"\n用超力加权组 CR 作默认时，早期记录选出 5,199 个试次给 A，后四点平均多成功 {left['wins_per_window']:.2f} 局，比打乱后再选多 {inc['wins_per_window']:.2f} 局。若直接用成绩更高的 A 作默认，再改选一部分给 CR，只多 {rev['wins_per_window']:.2f} 局，同时区间包含零。现有数据不足以支持按初态切换能超过全用 A。")
    print('\n## 把后四点每一局都加回去')
    print('\n每对按左组减右组计。左右独胜指同一试次只有该组成功，累计四个点。涉及的初态数按行去重，同一初态会因剔除的试次不同而分到多行。')
    print('\n|左 / 右|早期其他试次|试次数|涉及初态|左独胜|右独胜|每点净增|\n|---|---|---|---|---|---|---|')
    for j,(l,r) in enumerate(pairs):
        for name,(n,u,a,b) in zip(['左领先','右领先','平手','没有其他试次'],tab[:,j].sum(0)):
            print(f'|{l} / {r}|{name}|{n:,}|{u:,}|{a:,}|{b:,}|{(a-b)/4:+.2f}|')
    print('\n## 按任务拆开看')
    print('\n下表是每个任务每点 20,480 局的平均净增。列出原始差值，不对任务逐项作统计判断。')
    print('\n|左减右|大齿轮|16 毫米销|12 毫米销|圆杆|RJ45|合计|\n|---|---|---|---|---|---|---|')
    for j,(l,r) in enumerate(pairs):
        z=(tab[:,j,:,2]-tab[:,j,:,3]).sum(1)/4
        print('|'+l+' − '+r+'|'+'|'.join(f'{v:+.2f}' for v in [*z,z.sum()])+'|')
    print(f"\n按[事先约定](CARRY_PLAN_CN.md)，同库、同任务、同重复次数内交换整组晚期试次并在组内随机换位，直接算期望。按库和任务分 25 层，重抽 37,530 个初态 5,000 次，每次重算打乱期望和分母，临界倍数 {d['critical']:.5f}。区间只表示五库抽样不确定性。同一训练线不同轮数共享历史，结论不外推到独立训练。这一诊断不参与选模型或训练采样。")
    print('\n复算见[九组长训结果](NINE_LONG_RESULT_CN.md)、[分项统计](carryResult97.json)和[计算程序](carry_stats.py)。')


if __name__=='__main__':
    render(Path(sys.argv[1]))
