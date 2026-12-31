"""Plot only measured native-noise outcomes. Never fill the missing P checkpoints."""
from pathlib import Path
from hashlib import sha256
import json,sys,numpy as np
from case_cut_plot import plt,font,INK,SLATE,GEAR,HAND,BASE,BAD,SOFT

N=102400
DIR=Path(__file__).resolve().parent


def load(name):
    d=json.loads((DIR/(name+'.json')).read_bytes())
    assert d['trials']==N and d['slots']==37530
    return d


def read():
    keys=('bank','seed','initial','slots')
    def match(d):
        g=[[r[k] for k in keys] for r in d['records']]
        assert len(g)==5
        return g
    ref=match(load('wpickPoint85'))
    def tally(f):
        x=load(f)
        assert match(x)==ref,f
        a=[x['totals'][k] for k in x['order']]
        for v in a:
            assert sum(v['by_task'])==v['success']
            assert len(v['safety'])==5 and all(sum(t)==N//5 for t in zip(v['by_task'],v['safety'],v['timeout'],strict=True))
        assert a[0]['success']==101378 and x['order'][0]=='s84plain84'
        return np.array([N-v['success'] for v in a])
    panel=load('roadHistory117all')
    for k,h in panel['inputs'].items():
        assert sha256((DIR/k).read_bytes()).hexdigest()==h
    assert panel['methods']==['D','DR','F','A','CR'] and panel['ages']==list(range(85,101))
    v=np.asarray(panel['counts'])
    assert v.shape==(3,5,16,5) and np.all(v.sum((0,1))==N)
    h=N-v[0].sum(0)
    a=np.full((24,3),np.nan)
    a[:16,1:]=h[:,[1,3]]
    for j in [*range(85,93),*range(96,101)]:
        f='hundredPoint'+str(j)
        assert 'plain' in load(f)['order'][1]
        a[j-85,0]=tally(f)[1]
    for j in range(101,109):
        f='roadPoint'+str(j)
        assert all(t in k for t,k in zip(('plain','backdeep','stepwise'),load(f)['order'][1:],strict=True))
        a[j-85]=tally(f)[1:]
    x=a.reshape(6,4,3).mean(1)
    assert x[3:,2].tolist()==[821.75,830.25,865.75]
    assert x[3].tolist()==[1088.5,878.75,821.75] and np.isnan(x).sum()==1
    y=np.stack([tally('wpickPoint'+str(i))[1:] for i in [85,86]])
    assert y.tolist()==[[1032,716,1203],[1068,806,1144]]
    assert np.all(y[:,0]==a[:2,0])
    print(x.tolist(),y.tolist())
    return x,y


def plot(dest):
    x,y=read()
    fig=plt.figure(figsize=(13.3,5.45),facecolor='white')
    def write(x,y,s,size=11,color=INK,bold=False,ha='left'):
        fig.text(x,y,s,color=color,fontproperties=font(size,bold),ha=ha,va='center')
    write(.03,.936,'同样从 84 千轮出发，哪种取数方式留下的失败更少？',18,INK,True)
    write(.03,.861,'每点 102,400 次装配  /  原推理噪声  /  纵轴为失败次数，越低越好  /  两图使用相同刻度',11,SLATE)
    left=fig.add_axes([.083,.229,.492,.461])
    right=fig.add_axes([.671,.229,.291,.461])
    write(.038,.773,'改变开局和重练时点  ·  每四点均值',13,INK,True)
    write(.635,.773,'采四倍再选一份  ·  单点',13,INK,True)
    for ax in [left,right]:
        ax.set_ylim(610,1260)
        ax.set_yticks([700,900,1100])
        ax.grid(axis='y',color='#dce5eb',lw=.85)
        ax.tick_params(length=0,labelsize=10,pad=6,colors=SLATE)
        for s in ('top','right','left'):ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#c8d3df')
    left.set_xlim(-.29,5.89)
    left.set_xticks(range(6),['85–88','89–92','93–96','97–100','101–104','105–108'])
    for j,c,m,l in [(0,SLATE,'o','原库'),(1,HAND,'s','提前 8 步'),(2,GEAR,'D','动态重开')]:
        left.plot(range(6),x[:,j],color=c,marker=m,lw=2.35,ms=6,label=l)
        left.text(5.14,x[-1,j]+(14 if j==1 else -16 if j==2 else 0),f'{x[-1,j]:,.2f}',color=c,va='center',fontproperties=font(10,True))
    left.legend(ncol=3,loc='lower left',frameon=False,prop=font(10),labelcolor='linecolor',columnspacing=1.6)
    right.set_xlim(-.56,1.62)
    right.set_xticks([0,1],['85','86'])
    for j,c,m,l in [(2,BASE,'s','随机'),(0,SLATE,'o','原库'),(1,GEAR,'D','按优势')]:
        right.plot([0,1],y[:,j],color=c,marker=m,lw=2.3,ms=6)
        for k in range(2):
            right.text((1.089 if k else -.091),y[k,j],(l if not k else '')+f' {y[k,j]:,}',color=c,ha='left' if k else 'right',va='center',fontproperties=font(10,True))
    write(.03,.107,'横轴为训练轮次（千轮）。原库在 93–96 千轮只有末点，四点均值留空。右图的随机组和按优势组用相同的四倍采集预算。',10.1,SLATE)
    write(.03,.052,'左图中动态重开最近三段平均失败 821.75、830.25、865.75 次。右图只覆盖首两点，不能据此判断长期排序。',10.1,SLATE)
    fig.savefig(dest,dpi=168)
    plt.close(fig)


if __name__=='__main__':plot(Path(sys.argv[1]))
