"""Show both replays with per-task denominators, using only the archived summaries."""
from pathlib import Path
import json
import argparse
import hashlib

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(base,name,sha=None):
    b=(base/(name+'.json')).read_bytes()
    if sha:
        assert hashlib.sha256(b).hexdigest()==sha
    return json.loads(b)


def data(base):
    tags=['start_random','start_assembled','start_near_assembled','start_pick',
          'grasped_near_goal','start_grasped','start_near_grasped']
    runs=[]
    for key,stem in [('confirmScore49','copyScore'),('confirmVariants52','copyHostThin')]:
        held=read(base,key+'Cells')
        r=read(base,key,held['source'])
        assert r['tasks'][4]=='rj45' and held['tags']==tags
        train=[]
        for j,seed in enumerate(r['plan']['first_seeds'],1):
            z=read(base,stem+str(seed)+'Cells')
            ref=read(base,stem+str(seed),z['source'])
            assert ref['control']==r['training'][f'c{j}']['model']['sha']
            assert ref['candidate']==r['training'][f'm{j}']['model']['sha']
            assert z['first']==seed and z['tags']==tags and z['method']==r['plan']['method']
            train.append(z['cells'][4::5])
        def share(field):
            counts=np.array([[x[field] for x in worker] for worker in train]).sum(0)
            assert counts.shape==(7,) and (counts>0).all()
            return 100*counts/counts.sum()
        a=np.array([share(k) for k in ('ordinary_closed_roots','copies','ordinary_steps','loss_mass')])
        net=np.array([x['net'] for x in held['cells'][4::5]])
        np.testing.assert_array_equal(net.sum(0),held['tasks'][4]['net'])
        runs.append((a,net.sum(1)))
    return runs


def plot(base,dest,zh=False):
    def tr(a,b):
        return b if zh else a
    mpl.rcParams.update({'font.family':tr('DejaVu Sans','Noto Sans CJK JP'),'font.size':11})
    ink,sub,line,blue,hot='#112e3f','#466071','#dae4eb','#385e9d','#b95224'
    fig=plt.figure(figsize=(13,8.3),facecolor='white')
    def put(x,y,s,c=ink,w='normal',size=11,ha='left'):
        fig.text(x,y,s,fontsize=size,color=c,weight=w,va='center',ha=ha)
    put(.035,.95,tr('Where do the RJ45 copies go?','RJ45 的分裂副本去了哪些开局？'),w='bold',size=21)
    put(.035,.9,tr('Each set pools two independent training pairs. Percentages are shares within RJ45.','每种设置合并两对独立训练。各列百分比的分母均为本设置下 RJ45 的相应总量。'),sub)
    titles=tr(['Risk, 50% capacity','Risk divided by path product, 25% capacity'],
              ['每步按风险分裂，名额 50%','风险除以沿途分支数乘积，名额 25%'])
    rows=tr(['Random','Assembled','Near assembly','Pick','Grasped near goal','Grasped','Near grasp'],
            ['随机','已装配','接近装配','拾取','已抓住且接近目标','已抓住','接近抓取'])
    for j,(a,net) in enumerate(data(base)):
        y=.84-.372*j
        put(.035,y,titles[j],w='bold',size=14)
        put(.035,y-.046,tr('Start','开局类别'),sub,'bold',10)
        put(.235,y-.046,tr('Ordinary starts','普通组完整开局'),blue,'bold',10)
        put(.42,y-.046,tr('Added copies','分裂组新增副本'),hot,'bold',10)
        put(.735,y-.046,tr('PPO loss share','损失系数占比'),sub,'bold',10,'center')
        put(.951,y-.046,tr('Net wins','净增成功局数'),sub,'bold',10,'right')
        for i,s in enumerate(rows):
            h=y-.087-i*.039
            if i==2:
                fig.add_artist(mpl.patches.Rectangle((.028,h-.018),.94,.036,transform=fig.transFigure,fc='#fff3e6',ec='none'))
            put(.035,h,s,w='bold' if i==2 else 'normal')
            for k,x,color in ((0,.235,blue),(1,.42,hot)):
                fig.add_artist(mpl.patches.Rectangle((x,h-.006),.00194*a[k,i],.012,
                               transform=fig.transFigure,fc=color,ec='none'))
                put(x+.119,h,f'{a[k,i]:.1f}%',color,size=10)
            put(.735,h,f'{a[2,i]:.2f}%   →   {a[3,i]:.2f}%',ha='center',size=10)
            put(.951,h,f'{net[i]:+d}',ha='right',w='bold')
    put(.035,.077,tr('Loss share shows ordinary PPO → split PPO after normalization. Net wins count additional successes across both test pairs.',
            '损失系数占比为普通组 → 分裂组，经每批归一化。净增成功局数为两对策略在独立测试中合计的成功数差。'),sub,size=10)
    put(.035,.043,tr('The runs used different training seeds and evaluation tables. Start types were inspected after evaluation.',
            '两种设置使用不同的训练种子和测试库。开局类别是在评测后拆分的，仅作描述。'),sub,size=10)
    fig.savefig(dest,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--zh',action='store_true')
    args=p.parse_args()
    plot(args.source,args.dest,args.zh)
