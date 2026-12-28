"""Link the two preregistered frozen studies to the training endpoints."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm, ticker
from packet_note import read,check,load_run,PARENT,PAIRS

ROOT=Path(__file__).resolve().parent
INK='#132d40'
SUB='#486276'
GRID='#dce5e9'
BLUE='#34669c'
GREEN='#006d65'
ORANGE='#a94a14'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-'


def frozen(root):
    rows=[]
    for stem,seed,n,keys in [('balance',97849,18,('sweep_BC_variance','mini_BC_variance')),
                             ('update',976096,13,('BC_variance',))]:
        r=read(root/f'{stem}Results97.json')
        assert (r['n'],r['seed'],r['actor'],r['codes'],r['draws'])==(96,seed,PARENT,'CRB',10000)
        assert r['source']==sha256((root/f'{stem}Gram97formal.json').read_bytes()).hexdigest()
        assert len(r['rows'])==n
        for k in keys:
            v=r['rows'][k]
            x=v['point']
            a,b=v['lo'],v['hi']
            np.testing.assert_allclose([a,b],x+r['critical']*v['se']*np.array([-1,1]))
            assert -78<a<=x<=b<38
            rows.append([x,a,b])
    return rows


def trained(q,t):
    check(q,t)
    rows=[]
    for k in PAIRS:
        r=q['items'][k+'_mean']
        a,b=r['joint'] if r['joint'] is not None else (r['pp'],r['pp'])
        assert a<=r['pp']<=b
        rows.append([r['pp'],a,b])
    return rows


def chart(file,probe,run,sample=False):
    fig=plt.figure(figsize=(14,7.1),facecolor='white')
    def label(x,y,s,sz=11,c=INK,bold=False,side='left'):
        style='Bold' if bold else 'Regular'
        fp=fm.FontProperties(fname=FONT+style+'.ttc')
        fig.text(x,y,s,fontproperties=fp,fontsize=sz,ha=side,va='center',color=c)
    label(.04,.928,'平衡分组后，梯度、参数更新和装配成功率怎样变化？',20,INK,True)
    label(.04,.857,'从同一份 84,000 轮模型出发。平衡组和随机组每轮多收三份数据，四组等概率抽一组交给原 PPO。',12,SUB)
    label(.04,.749,'冻结起点  ·  平衡组相对原顺序的方差变化',14,INK,True)
    label(.54,.749,'实际续训  ·  五库成功率差',14,INK,True)
    label(.04,.686,'越低越好，单位为百分比',11,SUB)
    label(.54,.686,'85、86 千轮平均，越高越好，单位为百分点',11,SUB)
    if sample:
        label(.964,.93,'排版测试',11,ORANGE,True,'right')
    for i,(data,names) in enumerate([(probe,['整段梯度','首小批梯度','20 步参数增量']),
                                 (run,['平衡 − 常规','平衡 − 随机','随机 − 常规'])]):
        pos=.04+.50*i
        ax=fig.add_axes([pos+.112,.293,.248,.328])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(-.5,2.5)
        ax.tick_params(length=0,labelsize=10,pad=6,colors=SUB)
        if i:
            bound=1.09*np.max(np.abs(data))
            ax.set_xlim(-max(.025,bound),max(.025,bound))
            ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5,symmetric=True))
        else:
            ax.set_xlim(-80,40)
            ax.set_xticks([-75,-50,-25,0,25])
        ax.grid(axis='x',color=GRID,zorder=-2)
        ax.axvline(0,color=INK,lw=1)
        for j,(v,a,b) in enumerate(data):
            y=.293+.328*(2.5-j)/3
            c=BLUE if i else GREEN if v<0 else ORANGE
            label(pos,y,names[j],11.4)
            ax.hlines(2-j,a,b,color=c,lw=2.8,zorder=3)
            ax.vlines([a,b],2-j-.046,2-j+.046,color=c,lw=1.3,zorder=3)
            ax.scatter([v],[2-j],color=c,marker='D',edgecolor='white',lw=.6,s=33,zorder=4)
            label(pos+.419,y,f'{v:+.3f}' if i else f'{v:+.2f}%',12,c,True,'right')
    label(.04,.170,'横线为各自试验的 95% 同时区间，窄区间可能被点覆盖。两项冻结检验各用 96 个独立数据池，梯度和参数增量分别测量。',10.8,SUB)
    label(.04,.111,'常规组沿用原采集方式。每点每组测试 102,400 局，按原初态配对。成功率区间不包含重复训练的波动。',10.8,SUB)
    fig.savefig(file,dpi=142,facecolor='white',metadata={'Software':'AlphaNIST'})
    plt.close(fig)


if __name__=='__main__':
    if sys.argv[1:2]==['test']:
        from test_packet_note import case
        for good in (True,False):
            q,t=case(good)
            data=trained(q,t)
        chart(sys.argv[2],frozen(ROOT),data,sample=True)
    else:
        _,_,q,t,_=load_run(ROOT)
        chart(sys.argv[1],frozen(ROOT),trained(q,t))
