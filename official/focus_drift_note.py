"""Short, reproducible first-thousand audit for focus training. Needs no model files."""
from pathlib import Path
from hashlib import sha256
import json,sys

HERE=Path(__file__).resolve().parent
SHA='32cca99f2d63c2f5807ef484e2074109d3673d7e730ee95034de278ba43de9f0'
MOTION='44d689ac05bb7a37e5d658958eab8ef55da430cb71e55ead42e406213d58d7d2'
ARMS={'E':'focusbase','F':'focuspair','G':'focusmean','H':'riskmean'}


def verified(folder):
    def read(name,expect):
        raw=(folder/name).read_bytes()
        assert sha256(raw).hexdigest()==expect,name
        return json.loads(raw)
    data=read('focusDrift89.json',SHA)
    m=read('focusMotion73.json',MOTION)
    assert data['reference']==MOTION and data['start']==m['initial'] and data['inputs']==m['inputs']
    assert data['samples']==m['samples']==9600 and data['sd']==m['sd']
    assert data['ages']==list(range(72200,73001,200)) and set(data['rows'])==set(ARMS.values())
    assert data['budget']==32*8192*100
    out={}
    for tag,k in ARMS.items():
        x=data['rows'][k]
        w=x['windows']
        assert [r['at'] for r in w]==list(range(100,1001,100))
        for r in w:
            assert len(r['tasks'])==5
            assert [sum(a) for a in zip(*r['tasks'],strict=True)]==[r[z] for z in ('steps','done','success','safety','timeouts')]
            assert all(n==s+b+t for _,n,s,b,t in r['tasks'])
            assert r['steps']==data['budget'] and r['safety']>=r['abnormal'] and r['safety']>=r['simultaneous']
        d={int(i)-72000:v for i,v in x['drift'].items()}
        assert sorted(d)==list(range(200,1001,200))
        assert d[1000]['original']==m['rows'][k]['metrics'][0]
        assert x['records']['73000']['sha']==m['rows'][k]['sha']
        for t,rec in d.items():
            p=rec['parts']
            z=rec['original']['executed7']
            assert z['n']==9600 and abs(z['motion']**2-sum(v*v for v in p['joint_rms']))<1.e-9
            assert abs(z['motion']**2-(z['coefficient']*z['advice'])**2-z['orthogonal']**2)<1.e-9
            assert abs(sum(p['share'])-1.)<1.e-9 and abs(sum(p['joint_share'])-1.)<1.e-9
            a=rec['angles']
            assert abs(a['current']['dot']-a['initial']['dot']-sum(rec['interaction']))<1.e-10
            assert abs(a['current']['outward']*9600-round(a['current']['outward']*9600))<1.e-8
        v=m['rows'][k]['metrics']
        rem=sum(z['executed7']['n']*z['executed7']['orthogonal']**2 for z in v[1:])
        assert len(v)==6 and [z['executed7']['n'] for z in v[1:]]==[1920]*5
        d[1000]['task_fraction']=1.-rem/(9600*v[0]['executed7']['motion']**2)
        out[tag]=(w,d)
    return out


def pct(v):
    return f'{v:.2%}'


def note(root):
    x=verified(root)
    p=print
    def line(*args):
        p('| '+' | '.join(map(str,args))+' |')
    def table(*names):
        p()
        line(*names)
        line('---',*['---:']*(len(names)-1))
    p('# 把局部建议反复加进训练后，策略在何时偏离？')
    p('\n**到第 200 轮，加线性动作项的两组已经移动了另两组约四倍的距离。** 此时训练成功率仍在 97% 附近。随后先出现大量超时，再转为安全失败。第 1,000 轮用当前策略重算建议，约 84% 的固定输入仍有继续向外的分量。单步建议有长度上限，累计训练位移没有。')
    p('\n这是对前 1,000 轮异常的事后诊断。[预先确定的八点五库比较](FOCUS_TRAIN_CN.md)单独进行。这里不调超参数，不挑检查点，也不使用额外仿真。')
    p('\n![训练中失败类型的变化和固定输入的策略偏移](focusDrift89.png)')
    p('\n## 训练中发生了什么')
    p('\nE 按动作敏感度分裂，F 在 E 上加两路成败差，G 在 E 上加线性动作项，H 按风险分裂并加相同线性项。下表每行都是 26,214,400 个仿真步，按该窗口结束的轨迹计数，含副本，不乘重要性权重。风险重采样、分支和时长都会改变分母。**这里的成功率不代表测试库表现。**')
    table('续训轮次','E 成功','F 成功','G 结束数','G 成功','G 安全失败','G 超时','H 结束数','H 成功','H 安全失败','H 超时')
    for i in range(10):
        a=[f'{100*i+1:,}–{100*(i+1):,}']
        for k,(w,_) in x.items():
            r=w[i]
            if k in 'GH':
                a.append(f'{r["done"]:,}')
            a.extend(pct(r[m]/r['done']) for m in (('success','safety','timeouts') if k in 'GH' else ('success',)))
        line(*a)
    p('\n分任务汇总后核回总轨迹数、仿真步数和失败数。安全失败包含模拟器异常、接触力超限或越界，同局同时达成成功也优先计安全失败。其余未成功才计超时。第 901–1,000 轮 G、H 超时占比回落时，安全失败率已接近 27%，不能把超时回落解读为策略恢复。')
    p('\n## 同样的输入，动作变了多少')
    p('\n使用五任务各 1,920 条相同的历史输入。逐关节计算限幅在 ±0.9 后的高斯动作期望，以每个关节在 72,000 轮时的动作标准差为单位，取新旧期望差向量 D。七关节距离为 √平均‖D‖²，夹爪单列。下表的“向外”指在**当前策略**上按当前建议试移一步，限幅后期望改变量与 D 的内积严格为正。E、F 也在固定输入上计算了这个方向，但没有把它用于训练。')
    table('续训轮次','E 距离','F 距离','G 距离','H 距离','E 向外','F 向外','G 向外','H 向外')
    for i in range(200,1001,200):
        z=[d[i] for _,d in x.values()]
        line(f'{i:,}',*(f'{r["original"]["executed7"]["motion"]:.3f}' for r in z),*(pct(r['angles']['current']['outward']) for r in z))
    p('\n第 1,000 轮把策略变化投到起点的一次建议上。所有输入共享一个投影系数，其平方投影占比为夹角余弦的平方。这是向量比较，投影系数不代表执行次数。')
    table('组','投影系数','沿原建议的平方占比','其余平方占比','夹爪均值漂移均方根','任一关节限幅概率')
    for k,(_,d) in x.items():
        z=d[1000]['original']
        j=z['executed7']
        line(k,f'{j["coefficient"]:.2f}',pct(j['cosine']**2),pct(1-j['cosine']**2),f'{z["gripper_rms"]:.3f}',pct(z['clipped_after']))
    p(f'\n允许五任务各拟合一个倍率后，G、H 能解释的距离平方分别为 {x["G"][1][1000]["task_fraction"]:.2%} 和 {x["H"][1][1000]["task_fraction"]:.2%}。不同输入上的倍率、变化中的建议方向、原 PPO 更新都可能参与。限幅概率下降不能排除方向偏离。')
    p('\n## 偏移集中在哪里')
    p('\n对第 1,000 轮，把策略网络权重、输入归一化和高斯标准差依次换成新值，平均全部六种替换顺序。每一部分的改变量与 D 做内积，再除以总距离平方，三项相加为 100%。负数表示在该方向上抵消其他变化。这是同输入的端点分解，不说明训练过程中的因果关系。')
    table('组','策略网络','输入归一化','标准差',*(f'关节 {j}' for j in range(1,8)))
    for k,(_,d) in x.items():
        v=d[1000]['parts']
        line(k,*(f'{a:.3%}' for a in v['share']),*(f'{a:.1%}' for a in v['joint_share']))
    p('\n右侧七列另按每个关节的距离平方分摊。G、H 的变化大部分来自均值网络，关节 2 和 7 合计约占一半。')
    p('\n## 建议有没有随偏移而减弱')
    p('\n对同一个当前策略，先把起点动作头的建议放在当前动作分布上，再换成以当前均值、价值和风险重算的建议。每种建议都按训练规则把线性系数放大 128 倍、向量长度限在 0.25。下表列出局部期望移动与 D 的平均内积，末两列对交换两组输入的次序取平均，之和等于内积变化。')
    table('组','起点建议','重算建议','均值输入贡献','价值与风险输入贡献')
    for k,(_,d) in x.items():
        r=d[1000]
        line(k,*(f'{u:.5f}' for u in (r['angles']['initial']['dot'],r['angles']['current']['dot'],*r['interaction'])))
    p('\nG、H 的建议沿偏移方向的平均分量都减弱了，但仍为正。训练实际通过优势项改变参数，动作上没有直接叠加这一步。这里的内积也不能给出下一次 PPO 更新量，也不能代表训练中实际遇到的所有状态。更值得验证的是相对固定起点限制总改变量，避免只给每次建议单独限幅。')
    p('\n[训练日志与中间模型摘要](focusDrift89.json) · [73 千轮七组固定输入](focusMotion73.json) · [提取](focus_subset.py) · [离线计算](focus_drift.py) · [图](focus_drift_plot.py) · [报告](focus_drift_note.py)')


if __name__=='__main__':
    assert len(sys.argv)==2
    note(Path(sys.argv[1]))
