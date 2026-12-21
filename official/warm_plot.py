"""Contrast pre-release calibration with the outcome of ordinary PPO."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from warm_score import gate


def draw(check,comparison,path,zh=False,*,preview=False):
    en=lambda a,b:b if zh else a
    if not preview:
        assert check['gate']==gate(check['report']) and check['gate']['passed']
        assert comparison['warm']['warm']['artifact']==check['artifact']
        assert check['selected']==comparison['warm']['warm']['variant']
    ages=check['report']['ages']
    x=np.arange(len(ages))
    assert list(ages)==list(map(str,[0,32,64,128,256,320]))
    n=[m['n'] for m in ages.values()]
    assert n[0]==81920 and np.all(np.diff(n)<=0) and n[-1]>=100
    expected=np.array([r['mean'] for r in ages.values()])*100.
    seen=np.array([r['rate'] for r in ages.values()])*100.
    assert all(abs(m['rate']*m['n']-m['failures'])<1.e-6 for m in ages.values())
    order=['start','original','direct','warm']
    models=[comparison['models'][key] for key in order]
    clean=np.array([m['success'] for m in models])
    safe=np.array([sum(m['safety']) for m in models])
    timeout=np.array([sum(m['timeout']) for m in models])
    assert np.all(clean+safe+timeout==20480)
    assert np.allclose([m['macro'] for m in models],clean/20480,rtol=0,atol=1.e-12)
    to_percent=100./20480
    ink='#132f3e'
    muted='#465e68'
    line='#d5e0e4'
    teal='#00746d'
    amber='#ca6524'
    blue='#3c6391'
    prefs={'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans','font.size':10.6,
           'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
           'axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0}
    prefs.update({'axes.spines.'+k:False for k in ['top','right','left','bottom']})
    with mpl.rc_context(prefs):
        fig,(a,b)=plt.subplots(1,2,figsize=(13,6.35),gridspec_kw=dict(width_ratios=[1.18,1]))
        fig.subplots_adjust(left=.076,right=.963,top=.668,bottom=.272,wspace=.47)
        title=en('Changing the reward after 53,000 updates','更换奖励后，先单独训练价值函数')
        if preview:
            title='TEST DATA  /  '+title
        fig.text(.04,.91,title,fontsize=20,weight='bold')
        caption=en('After the switch, clean success earns 0 and failure costs 1. The policy stays fixed during value fitting.',
                   '换奖励后，成功记 0，安全失败或超时扣 1。拟合价值函数时，固定策略、动作噪声和观测归一化。')
        fig.text(.041,.849,caption,fontsize=11.2,color=muted)
        fig.text(.041,.758,en('Before PPO   |   Eventual failure (%)','解冻前  ·  最终失败率（%）'),fontsize=13.5,weight='bold')
        fig.text(.565,.758,en('After PPO   |   Failure by cause (%)','续训后  ·  分原因失败率（%）'),fontsize=13.5,weight='bold')
        a.set_axisbelow(True)
        a.grid(axis='y',color=line,lw=.85)
        a.plot(x,seen,color=ink,marker='o',ms=6.6,lw=2.3,label=en('Observed','实际'))
        a.plot(x,expected,color=teal,ls='--',marker='s',ms=6.7,markerfacecolor='white',
               mew=1.7,lw=1.8,label=en('Mean prediction','价值预测均值'))
        a.set_xticks(x,[f'{key}\n{count:,}' for key,count in zip(ages,n,strict=True)])
        a.tick_params(axis='x',pad=8)
        a.set_yticks(np.arange(0,101,20))
        a.set_ylim(min(-4.,expected.min()-3),max(104.,expected.max()+3.))
        a.margins(x=.065)
        a.set_xlabel(en('Actions completed   /   episodes still active','已完成动作数  /  仍在进行的回合数'),labelpad=10)
        a.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,1.013))
        b.set_axisbelow(True)
        b.grid(axis='x',color=line,lw=.85)
        ypos=np.arange(4)[::-1]
        b.barh(ypos,safe*to_percent,.47,color=blue,label=en('Safety','安全失败'))
        b.barh(ypos,timeout*to_percent,.47,left=safe*to_percent,color=amber,label=en('Timeout','纯超时'))
        width=max(5.,5*np.ceil((safe+timeout).max()*to_percent/5.))
        b.set_xlim(0,width*1.30)
        b.set_xticks(np.linspace(0,width,5))
        b.set_ylim(-.66,3.72)
        b.set_yticks(ypos,en(['Start','Original reward','Direct switch','Value warm-up'],
                             ['起点','原奖励','直接更换奖励','先训价值函数']))
        b.tick_params(axis='y',pad=8)
        b.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.04,-.12),ncol=2)
        for y,value in zip(ypos,clean,strict=True):
            b.text(width*1.285,y,f'{value*to_percent:.2f}%',ha='right',va='center',weight='bold',color=ink)
        b.text(width*1.285,3.55,en('Success','成功率'),ha='right',va='center',color=muted)
        notes=[en('Left   Independent replay, uncapped, 350-action limit. Each point uses the episodes that reached that age.',
                  '左图用独立的 81,920 局不限幅轨迹，最多 350 步，只统计走到该步的回合。'),
               en('Right   20,480 matched validation trials with a 0.9 action cap and a 375-action limit. One run per arm, 1,000 updates each.',
                  '右图用同一批 20,480 局验证，动作限幅系数 0.9，最多 375 步。各续训组均更新 1,000 次，每组只训练一次。')]
        for i,line_text in enumerate(notes):
            fig.text(.041,.092-i*.045,line_text,fontsize=10,color=muted)
        fig.savefig(path,dpi=150,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('check',type=Path)
    p.add_argument('comparison',type=Path)
    p.add_argument('plot',type=Path)
    p.add_argument('--zh',action='store_true')
    args=p.parse_args()
    draw(json.loads(args.check.read_text()),json.loads(args.comparison.read_text()),args.plot,args.zh)
