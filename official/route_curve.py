"""Validation choices and their actual closed-loop contrasts on the frozen test panel."""
from pathlib import Path
import math
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from fixed_five import STAMP
from route_report import NAMES, MODES, source
from route_selection import choose


def values(folder,name):
    valid,_=source(folder,'Validation',name)
    test,_=source(folder,'Test',name)
    lock,h=source(folder,'Lock',name)
    assert h==test['validation_lock']==valid['proof']
    assert test['manifest']==STAMP and test['models']==lock['proof']
    assert valid['name']==name and name in NAMES
    cuts=valid['early']['rows'][2:8]
    level=lock['interior']['step']['level']
    assert len(cuts)==6 and choose(cuts)['level']==level==valid['level']
    assert all(r['mode']=='step' for r in cuts)
    assert [r['level'] for r in cuts]==sorted([r['level'] for r in cuts],reverse=True)
    def endpoints(d,band):
        assert d[band][0]<=d[band][1]
        return (d['pp'],*d[band])
    def row(a,ref,band):
        return endpoints(a['vs_'+ref],band)
    items=[]
    for r in cuts:
        items.append((0,r['mode'],r['level'],r['new']/r['actions'],
                      [row(r,k,'simultaneous') for k in ('old','new')]))
    for j,m in enumerate(('step','start')):
        r=valid['confirm']['rows'][j+2]
        assert r['level']==lock['interior'][m]['level'] and r['mode']==m
        items.append((1,m,r['level'],r['new']/r['actions'],[row(r,k,'interval') for k in ('old','new')]))
    for m in ('step','start'):
        t=test['routing'][m]
        assert t['level']==lock['interior'][m]['level']
        observed=[]
        for k in ('old','new'):
            d=test['pairs'][m+'_minus_'+k]['outcomes']['clean']
            assert test['counts'][m]['success']-test['counts'][k]['success']==d['net']
            assert abs(d['macro']['pp']-d['net']/1024)<1.e-10
            observed.append(endpoints(d['macro'],'interval'))
        items.append((2,m,t['level'],t['pooled']['fraction'],observed))
    assert all(0<=r[3]<=1 for r in items) and len(items)==10
    return items,level,MODES[test['selected']['step']]


def plot(items,level,name,decision,output):
    mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    navy='#142F46'
    gray='#51667A'
    teal='#006A6D'
    violet='#6A528B'
    fig=plt.figure(figsize=(13.4,8.8))
    def text(x,y,s,sz=11,bold=False,c=navy,align='left'):
        fig.text(x,y,s,va='center',ha=align,fontsize=sz,color=c,weight='bold' if bold else 'normal')
    text(.039,.949,'按失败风险切换策略，成功率有没有提高？',20,True)
    text(.04,.894,f'新策略为{NAMES[name]}，旧策略为官方 54,000 轮。逐步路由入选阈值为 {level:.6g}，'
         f'在四张验证表上与两端一起比较时选中{decision}。',11.4,False,gray)
    for x,title in ((.04,'阶段'),(.155,'规则'),(.245,'风险阈值'),(.335,'新动作占比')):
        text(x,.81,title,10.7,True)
    text(.542,.81,'相对全旧的成功率差（百分点）',11.3,True,align='center')
    text(.833,.81,'相对全新的成功率差（百分点）',11.3,True,align='center')
    y=[.752-.051*i for i in range(6)]+[.421,.370,.293,.242]
    for i,label in [(0,'前两张验证表'),(6,'后两张复核表'),(8,'固定五库测试')]:
        text(.04,y[i],label,10.5,True)
    for bound in (.781,.458,.332,.208):
        fig.add_artist(plt.Line2D([.037,.965],[bound,bound],transform=fig.transFigure,color='#D7E1E7',lw=.85))
    max_width=max(abs(x) for r in items for col in r[4] for x in col)
    step=.10
    limit=max(.1,math.ceil(max_width*1.06/step)*step)
    axes=[]
    for center in (.542,.833):
        ax=fig.add_axes([center-.118,.208,.236,.573])
        ax.set_ylim(.208,.781)
        ax.set_xlim(-limit,limit)
        ax.set_yticks([])
        ax.set_xticks([-limit,-limit/2,0,limit/2,limit])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if abs(x)<1.e-8 else f'{x:+.2f}'))
        ax.tick_params(length=0,pad=6,labelsize=10,colors=gray)
        ax.grid(axis='x',color='#E5EBEF',lw=.7)
        ax.axvline(0,color='#8295A4',lw=1.1,zorder=1)
        ax.set_facecolor('none')
        for s in ax.spines.values():
            s.set_visible(False)
        axes.append(ax)
    for (section,mode,cut,fraction,est),where in zip(items,y,strict=True):
        selected=mode=='step' and cut==level
        color=teal if selected else violet if mode=='start' else gray
        if selected and section==0:
            fig.add_artist(plt.Rectangle((.037,where-.021),.928,.042,facecolor='#E3F3F1',
                                         edgecolor='none',transform=fig.transFigure,zorder=-1))
        label='逐步 · 入选' if selected and section==0 else MODES[mode]
        text(.155,where,label,10.4,selected,color)
        text(.245,where,f'{cut:.6g}',10.4,selected,color)
        text(.383,where,f'{fraction:.2%}',10.4,selected,color,'right')
        for ax,(v,lo,hi) in zip(axes,est,strict=True):
            ax.hlines(where,lo,hi,lw=1.9,colors=color)
            ax.vlines([lo,hi],where-.006,where+.006,colors=color,lw=1.5)
            ax.scatter([v],[where],s=40 if selected else 31,color=color,
                       marker='o' if mode=='step' else 's',zorder=4)
    text(.04,.105,'点在零线右侧表示成功率更高。前两表的六档逐步路由使用 95% 同时区间，分别对全旧和全新计算。',10.5,c=gray)
    text(.04,.059,'复核与测试使用按初态槽配对重抽的逐项 95% 区间。仅开局只判一次，逐步允许多次切换。两种规则均实跑，即使验证更偏向单模型。',10.5,c=gray)
    fig.savefig(output,dpi=137)
    plt.close(fig)


if __name__=='__main__':
    assert len(sys.argv)==3
    model=sys.argv[1]
    stats,cut,decision=values(Path(__file__).parent,model)
    plot(stats,cut,model,decision,Path(sys.argv[2]))
