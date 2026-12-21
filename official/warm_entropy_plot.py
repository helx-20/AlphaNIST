"""Show the two matched warm-start runs with and without the entropy bonus."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


def series(d):
    tr=d['training']
    assert tr['parameters']['warm']==.006 and tr['parameters']['zero']==0
    assert tr['production_steps']==262144000
    curves={}
    lo=d['models']['start']['telemetry']['arm_std']
    for key in ('warm','zero'):
        r=tr['runs'][key]
        table=d['models'][key]
        a=r['trace']
        w=r['outcomes']['windows']
        assert [e['update'] for e in a]==list(range(100,1001,100)) and len(w)==10
        assert all(x['steps']==y['actions']==26214400 for x,y in zip(w,a,strict=True))
        assert sum(e['timeout'] for e in w)==r['outcomes']['all']['timeout']
        assert r['points'][-1]==table['telemetry']
        assert abs(a[-1]['arm_std']-table['telemetry']['arm_std'])<1.e-10
        assert all(0<=e['timeout']<=e['steps'] for e in w)
        assert all(np.isfinite(x['arm_std']) and x['arm_std']>0. for x in a)
        t=[1.e4*e['timeout']/e['steps'] for e in w]
        totals=np.array([table[k] for k in ('by_task','safety','timeout')])
        assert totals.shape==(3,5) and (totals>=0).all() and (totals.sum(0)==4096).all()
        assert table['success']==totals[0].sum()
        curves[key]=([lo]+[e['arm_std'] for e in a],t)
    assert d['models']['warm']['telemetry']['sha']!=d['models']['zero']['telemetry']['sha']
    g=d['paired']['zero_minus_warm']
    assert len(d['tasks'])==5 and d['tasks'][-1]=='rj45'
    tasks=['macro']+d['tasks']
    vals=np.array([[g[k]['pp'],*g[k]['interval']] for k in tasks])
    assert vals.shape==(6,3) and np.isfinite(vals).all() and (vals[:,2]>=vals[:,1]).all()
    delta=np.subtract(*[d['models'][k]['by_task'] for k in ['zero','warm']])
    np.testing.assert_allclose(delta/4096*100.,vals[1:,0],atol=1.e-10)
    np.testing.assert_allclose(delta.sum()/20480*100.,vals[0,0],atol=1.e-10)
    return curves,vals


def draw(data,path,zh=False,*,preview=False):
    curves,gap=series(data)
    loc=lambda a,b:b if zh else a
    ink='#112c3c'
    slate='#435c6b'
    rule='#d6e1e6'
    gold='#b85519'
    teal='#00736c'
    navy='#225586'
    rc={'font.family':'Noto Sans CJK JP' if zh else 'DejaVu Sans','font.size':10.4,
        'text.color':ink,'axes.labelcolor':slate,'xtick.color':slate,'ytick.color':slate,
        'axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0}
    rc.update({'axes.spines.'+d:False for d in ('top','bottom','left','right')})
    with mpl.rc_context(rc):
        fig=plt.figure(figsize=(13,6))
        a=fig.add_axes([.064,.247,.211,.465])
        b=fig.add_axes([.363,.247,.217,.465])
        c=fig.add_axes([.737,.247,.226,.465])
        title=loc('After value warm-up, what changes without the entropy bonus?',
                  '先预热价值函数，再关闭熵奖励，会有什么变化？')
        fig.text(.04,.916,('TEST  /  ' if preview else '')+title,fontsize=18.4,weight='bold')
        fig.text(.041,.846,loc('Both start from 53,000 and train ordinary PPO for 1,000 updates. Only failure costs one. Both policies still sample actions.',
                              '两组均从 53,000 出发，用普通 PPO 续训 1,000 次。只有失败扣 1 分，两组都按策略随机采样动作。'),
                 size=11,color=slate)
        fig.text(.041,.759,loc('Arm standard deviation','七关节平均标准差'),size=12.3,weight='bold')
        fig.text(.331,.759,loc('Timeouts per 10k actions','每万步纯超时次数'),size=12.3,weight='bold')
        fig.text(.661,.759,loc('Success change, zero vs 0.006','关闭熵奖励后的成功率变化'),size=12.3,weight='bold')
        for ax in (a,b):
            ax.grid(axis='y',color=rule,lw=.9)
            ax.set_axisbelow(True)
            ax.set_xlim(-26,1024)
            ax.set_xticks([0,250,500,750,1000])
            ax.set_xlabel(loc('PPO updates','PPO 更新次数'),labelpad=7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6,min_n_ticks=3))
        entries=[]
        for tag,color,marker,style in [('warm',gold,'s','--'),('zero',teal,'o','-')]:
            opt=dict(color=color,marker=marker,ls=style,ms=5.2,lw=2,
                     mfc=color if tag=='zero' else 'white',mew=1.5)
            sd,t=curves[tag]
            a.plot(np.arange(11)*100,sd,**opt)
            b.plot(np.arange(1,11)*100,t,**opt)
            text=loc('Coefficient 0.006','熵系数 0.006') if tag=='warm' else loc('Coefficient 0','熵系数 0')
            entries.append(Line2D([],[],label=text,**opt))
        b.set_ylim(bottom=0)
        fig.legend(handles=entries,ncol=2,loc='lower center',bbox_to_anchor=(.31,.045),
                   frameon=False,fontsize=10.8)
        names=loc(['Five tasks','Large gear','Peg 16','Peg 12','Rod 8','RJ45'],
                  ['五任务均值','大齿轮','矩形销 16','矩形销 12','圆销 8','RJ45'])
        c.axvline(0,lw=1.15,color='#829aa5')
        c.grid(axis='x',color=rule,lw=.8)
        c.set_axisbelow(True)
        for j,(v,left,right) in enumerate(gap):
            y=5-j
            col=teal if j==0 else navy
            c.plot([left,right],[y,y],lw=2.2 if j==0 else 1.65,color=col,marker='|',ms=8,mew=1.5)
            c.plot(v,y,marker='D' if j==0 else 'o',ms=7.6 if j==0 else 6.1,
                   mfc=col,mec='white',mew=.9)
        c.set_ylim(-.45,5.45)
        c.set_yticks(range(5,-1,-1),names)
        c.tick_params(axis='y',pad=8)
        c.get_yticklabels()[0].set_fontweight('bold')
        c.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        c.set_xlabel(loc('Percentage points  ·  95% intervals','百分点  ·  95% 配对区间'),labelpad=7)
        fig.text(.041,.033,loc('Training windows span 100 updates. Intervals resample initial slots across 20,480 paired trials and exclude training variation.',
                             '超时按每 100 次更新统计。验证共 20,480 局，按初态槽成对重抽。区间不含重新训练的波动。'),
                 color=slate,fontsize=10)
        fig.savefig(path,dpi=150,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('result',type=Path)
    ap.add_argument('plot',type=Path)
    ap.add_argument('--zh',action='store_true')
    args=ap.parse_args()
    draw(json.loads(args.result.read_text()),args.plot,args.zh)
