"""Counts are descriptive. The interval panel is the registered family from the same trials."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm, ticker
from seven_note import verify_report,CODES,N,LABEL
from seven_stats import AGES,PAIRS

INK='#182e46'
GRAY='#48647b'
GRID='#dbe4ea'
COLORS={'D':'#64788b','DR':'#a65718','F':'#006c69','A':'#674fa6'}
MARKERS=dict(D='s',DR='D',F='o',A='^')
BASE='/usr/share/fonts/opentype/noto/NotoSansCJK-'
FONT=fm.FontProperties(fname=BASE+'Regular.ttc')
BOLD=fm.FontProperties(fname=BASE+'Bold.ttc')


def plot(out,d,sums,demo=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.edgecolor':GRID,
                         'xtick.color':GRAY,'ytick.color':GRAY,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig=plt.figure(figsize=(13,7.4),facecolor='white')
    def label(x,y,text,size=11,bold=False,color=INK,ha='left'):
        fig.text(x,y,text,fontsize=size,fontproperties=BOLD if bold else FONT,color=color,ha=ha,va='center')
    label(.065,.94,('示例数据   ' if demo else '')+'从失败前几步重开，优势能否延续到十万轮？',22,True)
    label(.065,.879,'相同的七倍加份训练库  /  原推理噪声  /  每点 102,400 次  /  每四千轮重新建立存档',12,False,GRAY)
    ax=fig.add_axes([.077,.518,.868,.24])
    for i,m in enumerate(CODES):
        color=COLORS[m]
        v=[N-sums[m,a][0] for a in AGES]
        ax.plot(AGES,v,c=color,marker=MARKERS[m],markersize=5.7,markeredgecolor='white',lw=1.8)
        label(.28+.171*i,.81,m+'  '+LABEL[m],11,True,color)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID)
    ax.set_xlim(88.7,100.3)
    ax.set_xticks(AGES)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5,integer=True))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.tick_params(length=0,pad=7)
    for x in (92.5,96.5):
        ax.axvline(x,color=GRID,ls='--',lw=1)
    label(.065,.81,'失败次数',13,True)
    label(.97,.495,'千轮',10,False,GRAY,'center')
    label(.065,.402,'配对成功率差',13,True)
    label(.24,.401,'单位为百分点。左两图中正值表示前组成功更多，右图中正值表示相对表现向好。',10,False,GRAY)
    for j,(window,title) in enumerate(zip(('all','late','change'),('全段  89–100','末窗  97–100','末窗减首窗  (97–100) − (89–92)'))):
        x=.15+.281*j
        ax=fig.add_axes([x,.152,.236,.168])
        ax.set_ylim(-.7,5.7)
        label(x+.118,.353,title,11,True,INK,'center')
        vals=[v for l,r in PAIRS[:6] for w in ('all','late','change') for v in d['items'][l+'_'+r+'_'+w]['joint']]
        lim=max(.01,max(map(abs,vals))*1.09)
        ax.set_xlim(-lim,lim)
        ax.axvline(0,c='#8098ab',lw=1.3,zorder=0)
        ax.grid(axis='x',color=GRID,lw=.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5,symmetric=True))
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_yticks([])
        for i,(l,r) in enumerate(PAIRS[:6]):
            vals=d['items'][l+'_'+r+'_'+window]
            lo,hi=vals['joint']
            p=vals['pp']
            if j==0:
                label(.124,.152+.168*(5.7-i)/6.4,l+'−'+r,10,True,COLORS[l],'right')
            ax.plot([lo,hi],[5-i]*2,c=COLORS[l],lw=1.5,solid_capstyle='round')
            ax.scatter([p],[5-i],s=30,marker=MARKERS[l],c=COLORS[l],zorder=3)
    label(.065,.051,'横线为全部 36 项比较的同时 95% 区间。区间只反映评测初态抽样的波动。',10,False,GRAY)
    fig.savefig(out,dpi=150,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1],*verify_report())
