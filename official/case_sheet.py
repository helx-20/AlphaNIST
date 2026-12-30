"""One line per original failure. Evidence columns are explicitly split by source."""
from pathlib import Path
import numpy as np
import sys,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from collections import Counter

TASK=['齿轮','销16','销12','圆杆','网口']
TAG=['随机','装入','近孔','拾取','近目标','抓住','近抓']
NAME=['成功','超力','越界','超速','超时']
WIT=['本组','同档','原档','历史','未见']
INK='#112E43'
GREY='#455C6E'
JADE='#006D67'
WINE='#9D263A'
BLUE='#244E8C'
AMBER='#8E5314'


def font(size,heavy=False):
    return fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if heavy else 'Regular')+'.ttc',size=size)


def fmt(x):
    return str(int(round(x))) if abs(x)>=10 else f'{x:.1f}'


def triple(a):
    return ' / '.join(map(fmt,a))


def short(o):
    return NAME[o[0]]+str(o[1])


def evidence(r):
    w=r['witness']
    return WIT[w]+(str(r['other_won'])+'/'+str(r['other_cases']) if not w else '' if r['rare'] is None else '%02d'%r['rare'])


def note(r):
    t=r['tape']
    u=t['end']
    if t['code']==1:
        return f"{fmt(u['force'])} N"+(' 达标' if t['flags'][3] else '')
    if t['code']==2:
        return ' '.join(t['border'])+' / '+fmt(t['peak_jump'])+' mm'
    if t['code']==3:
        return f"关节{u['joint']} ×{u['speed']:.3f}"
    if t['code']==4:
        return f"最近 ×{t['min_goal']:.2f}"
    return f"{fmt(t['force_max'])} N 峰值"


def screen(rows,out):
    assert 1<=len(rows)<=36
    # Use the underlying figure size as a point-based grid, so Chinese columns do not depend on locale.
    W,H=1330,211+len(rows)*25
    fig=plt.figure(figsize=(W/86,H/86),dpi=112,facecolor='white')
    a=fig.add_axes([0,0,1,1]);a.set_xlim(0,W);a.set_ylim(H,0);a.axis('off')
    def label(x,y,s,size=9.6,color=INK,b=False,align='left'):
        return a.text(x,y,s,va='center',ha=align,color=color,fontproperties=font(size,b))
    def rect(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none'))
    label(22,24,'十万轮动态重开组   /   六成噪声逐例核查',17,INK,True)
    label(W-23,24,'F%03d – F%03d'%(rows[0]['number'],rows[-1]['number']),15,BLUE,True,'right')
    label(22,53,'原件的编号、起点、结局和成功记录固定不动。星号表示同时满足几何成功，仍按安全失败计。另测保持手臂目标不动，读松爪与合爪第一步接触力。',10.5,GREY)
    rect(18,72,650,25,'#DEEBF5');rect(668,72,541,25,'#D7F0EA');rect(1209,72,103,25,'#F4E7D8')
    for x,s,c in [(25,'原始记录',BLUE),(678,'同模型补录    ·    蓝绿色表示终止步和全部标志吻合，灰色表示不吻合',JADE),(1218,'另测',AMBER)]:label(x,84,s,10,c,True)
    xx=[25,76,124,219,379,471,563,678,776,914,1083,1218]
    for x,s in zip(xx,['编号','初态','任务 / 起点','起点偏 / 高 / 角','原件 / 步','成功见证','原噪声 / 步',
                       '补录 / 步','前一帧偏 / 高 / 角','最后偏 / 高 / 角','补录特征','松 / 合 (N)'],strict=True):
        label(x,111,s,9.6,INK,True)
    for i,r in enumerate(rows):
        t=r['tape']
        y=136+25*i
        if i%2==0:
            rect(18,y-12,1294,24,'#F2F6F8')
        if r['rare'] is not None:
            rect(463,y-12,94,24,'#F9E7DC' if r['witness']==4 else '#E6ECFC')
        show=lambda v:triple([v['rad'],v['z'],v['tilt']])
        vals=[f"F{r['number']:03d}",f"S{r['anon']:03d}",TASK[r['task']]+' / '+TAG[r['tag']],
              triple(r['pose_mm']),short((r['code'],r['length']))+('*' if r['flags'][3] else ''),
              evidence(r),short(r['original_noise']),short((t['code'],t['length'])),
              show(t['prev']) if t['prev'] is not None else '见起点',show(t['end']),note(r),
              fmt(r['opened']['force'])+' / '+fmt(r['closed']['force'])]
        for k,(x,v) in enumerate(zip(xx,vals,strict=True)):
            if 7<=k<=10:
                color=JADE if r['exact'] else '#667789'
            elif k==11:
                color=WINE if max(r['opened']['force'],r['closed']['force'])>50 else AMBER
            elif k==5 and r['witness']==4:
                color=WINE
            else:
                color=INK
            label(x,y,v,9.6,color,k in (0,4) or (k==7 and r['exact']))
    y=125+25*len(rows)
    a.plot([18,1312],[y,y],lw=.6,color='#AAC2D0')
    label(22,y+19,'偏、高、角依次为横向偏差（毫米）、相对高度（毫米）、倾角（毫弧度）。越界列给方向和相邻帧最大位移，超时列给距三个门槛最接近一帧的最大比值。',10.1,GREY)
    label(22,y+41,'本组分数为同初态成功次数 / 总次数。同档、原档、历史依次补查其他六成模型、原噪声、早期记录。未见后的两位数为疑点编号。补录相符也不能证明整条轨迹一致。',10.1,GREY)
    label(22,y+63,'上色以未舍入数为准。前一帧和最后一帧均取自动作后的补录，第一步前取起点。排查单独运行，原始分数与训练库均保持不变。',10.1,GREY)
    fig.savefig(out,dpi=112)
    plt.close(fig)


if __name__=='__main__':
    count,start=int(sys.argv[1]),int(sys.argv[2])
    assert count in (1,5) and start%36==0
    a=json.loads(Path(f'caseCard119part{count}.json').read_bytes())['items']
    rows=a[start:start+36]
    assert [r['number'] for r in rows]==list(range(start+1,start+1+len(rows)))
    screen(rows,sys.argv[3])
