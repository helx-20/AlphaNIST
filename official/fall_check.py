"""Compare archived paths with a no-contact fall from rest. No changes to the simulator."""
from pathlib import Path
import sys,json,hashlib
import numpy as np

D='51be12883a42a17dd207f0f46cdc259e05293609122bd52a3f0d32c838637cc1'
CONFIG={'isaaclab_tasks/isaaclab_tasks/contrib/nist/nist_env_cfg.py':'05831bca1fb4b70e714d303fef914ea4a27ada33a041e4f30e018924ba3b557f',
        'isaaclab/isaaclab/sim/simulation_cfg.py':'12b7f305e52fb7c55cda4bdef495436d62fa5b4aa4c8ec742330e701a2708513'}
INDEX=[1,4,5,9,10,11,13]
NAMES=['大齿轮','16 毫米销','12 毫米销','圆杆']


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def calc(a,task):
    z=task['pose']['lo'][2]-a['table']['high'][2]
    assert 30<z<237 and not np.any(task['pose']['velocity'])
    dt=.04/4/8
    steps=np.arange(20)*32
    drop=9810*dt*dt*(steps*(steps+1)/2)
    k=int(np.argmax(drop>=z))
    assert 2<=k<=6 and drop[k-1]<z<=drop[k]
    t=k*.04
    result=[]
    for m in ['policy',*a['modes']]:
        q=task[m]
        path=np.array(q['path'])
        assert path.shape==(q['n']+1,3) and q['side']==['x-'] and q['peak']==0
        assert q['n']>k and np.all(path[:-1,0]>=0) and path[-1,0]<0
        deviation=path[:,2]-path[0,2]+drop[:len(path)]
        xy=np.linalg.norm(path[:,:2]-path[0,:2],axis=1)
        assert np.abs(deviation[:k]).max()<.001 and np.max(xy[:k])<.001
        assert abs(deviation[k])>.1 and xy[k+1]>1
        result.append([float(np.abs(deviation[:k]).max()),float(xy[:k].max()),float(deviation[k]),
                       float(xy[k]),float(xy[k+1]),float(path[k+1,0]-path[0,0]),q['n']])
    return dict(case=task['case'],tag=task['tag'],task=task['task'],height=z,k=k,
                reach_ms=1000*t,prior_gap=z-drop[k-1],reference_gap=z-drop[k],measures=result)


def run(path,lab):
    assert digest(path)==D
    for name,h in CONFIG.items():
        assert digest(lab/name)==h
    a=json.loads(path.read_bytes())
    assert len(a['rows'])==42
    rows={}
    for i in INDEX:
        q=[calc(a,r) for r in a['rows'] if r['rare']==i]
        assert len(set((x['height'],x['tag'],x['task'],x['k']) for x in q))==1
        rows[f'R{i:02d}']=q
    w=np.array([p for v in rows.values() for x in v for p in x['measures']])
    assert w.shape==(115,7)
    return dict(archive=D,configuration=CONFIG,modes=['policy',*a['modes']],rows=rows,
                columns=['earlier_z_error_mm','earlier_xy_mm','current_dz_mm','current_xy_mm',
                         'next_xy_mm','next_dx_mm','cross_step'],low=w.min(0).tolist(),high=w.max(0).tolist())


def note(a):
    lo,hi=a['low'],a['high']
    print('# 七处工件越界，横移是从什么时候开始的？')
    print()
    print('**七处都是从空中开始。** 十万轮动态组在六成推理噪声下有 396 次失败，其中 23 次来自这七处。按原模型补录、手臂留在原位或抬离并分别松爪或合爪，五种记录中的工件都先竖直下落。在按初始姿态推算工件会碰到桌面的那一步，轨迹开始明显偏离自由落体，随后横移越过任务的 x 下限。')
    print()
    print('## 用初始高度预测横移出现的时间')
    print()
    print('![七处初态的下落、横移与越界时间](fall120.png)')
    print()
    print('高度取工件碰撞网格最低点到桌面碰撞盒顶面的间距。按工件从静止开始、姿态不变、只受重力的假设，找最低点首次落到桌面或以下的控制步。横移取这一步之后再过一个控制步时的水平总位移，区间覆盖该初态全部试次和五种记录。')
    print()
    print('|初态|工件|原失败|离桌高度（毫米）|预计到桌面（步）|再过一步横移（毫米）|越界（步）|')
    print('|---|---|---:|---:|---:|---:|---:|')
    for key,q in a['rows'].items():
        ref=q[0]
        d=np.array([p for r in q for p in r['measures']])
        def span(x,fmt):
            v=[format(float(t),fmt) for t in (x.min(),x.max())]
            return v[0] if v[0]==v[1] else '–'.join(v)
        print(f"|{key}|{NAMES[ref['task']]}|{len(q)}|{ref['height']:.1f}|{ref['k']}|{span(d[:,4],'.1f')}|{span(d[:,6],'.0f')}|")
    print()
    print(f"23 次原试次对应 115 条补录与对照轨迹，来自同样 7 个起点。在预计触桌前，水平位移与竖直下落误差均小于 0.001 毫米。预计触桌那一步，竖直位置比自由落体高 {lo[2]:.2f}–{hi[2]:.2f} 毫米。再过一步，工件水平位移均超过 1 毫米。最终都在第 {lo[6]:.0f}–{hi[6]:.0f} 步越界。")
    print()
    print('## 该先查什么')
    print()
    print('先核对这些任务是否要求机械臂处理从空中掉下、碰到桌面后立即横移的工件。若要求如此，就要检查策略能否在触桌前干预，以及真实工件在这个姿态下会怎样反弹。若不符合任务设计，应优先核对初态生成和释放时机。七处中六处来自随机起点，一处来自接近抓取的起点。')
    print()
    print('这里记录的装配件间接触力在上述轨迹中均为零。该传感器测的是工件和固定座，不能直接读出工件与桌面的力。这次按时序定位，不能代替接触点记录或实物对照。原件未保存逐帧轨迹。23 次已在先前未找到成功的 37 次中，不能重复加算。')
    print()
    print('## 复算条件')
    print()
    print('每个控制步 0.04 秒，分 4 次物理更新，每次 8 小步，每小步 h＝0.00125 秒。以先更新速度、后更新位置的离散自由落体作参照，第 j 个小步累计下落 9,810 × h² × j(j＋1) / 2 毫米。轨迹取归档的毫米坐标，保留四位小数。')
    print()
    print('[原始越界复查](CASE_MOTION_CN.md) · [逐例数据](fall120.json) · [计算程序](fall_check.py)')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    if len(sys.argv)>2:
        data=run(folder/'caseEdge119.json',Path(sys.argv[2]))
        with (folder/'fall120.json').open('x') as f:
            json.dump(data,f,sort_keys=True,separators=(',',':'),allow_nan=False)
            f.write('\n')
        print(data['low'],data['high'])
    else:
        note(json.loads((folder/'fall120.json').read_bytes()))
