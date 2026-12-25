"""Present score-only retiming and the independently fitted one-step delay."""
from pathlib import Path
import hashlib,json,math,sys

NAMES=('old32','old8','new32','new8')
LABEL=('原打分，32 步','原打分，8 步','重拟合，32 步','重拟合，8 步')


def summarize(rows):
    keys=set('cap used deferred filled under g t f tf ff online early last'.split())
    counts=dict(greedy_open=0,optimal_open=0,full_to_open=0,fewer=0,more=0,saved=0,extra=0)
    for r in rows:
        assert set(r)==keys and all(math.isfinite(v) for v in r.values())
        cap=r['cap']
        assert type(cap) is int and 0<=cap<=128
        for key in ('used','filled','deferred'):
            assert type(r[key]) is int and 0<=r[key]<=cap
        assert r['under']==int(r['used']<cap)
        eps=1.e-10*max(1.,r['f'])
        assert r['g']>=0 and r['online']>=0 and r['g']<=r['tf']+eps
        assert r['tf']<=min(r['t'],r['ff'])+eps
        assert max(r['online'],r['t'],r['ff'])<=r['f']+eps
        assert abs(r['early']+r['last']-r['online']+r['g'])<=eps
        diff=r['used']-r['filled']
        counts['greedy_open']+=int(r['used']<cap)
        counts['optimal_open']+=int(r['filled']<cap)
        counts['full_to_open']+=int(r['used']==cap and diff>0)
        counts['fewer']+=int(diff>0)
        counts['more']+=int(diff<0)
        counts['saved']+=max(diff,0)
        counts['extra']+=max(-diff,0)
    z={key:sum(r[key] for r in rows) for key in keys}
    assert z['g']>0 and z['under']==counts['greedy_open']
    assert counts['saved']-counts['extra']==z['used']-z['filled']
    return z,counts


def read(root):
    def load(f):
        raw=(root/f).read_bytes()
        return json.loads(raw),hashlib.sha256(raw).hexdigest()
    p,ph=load('timing76pilot.json')
    d,dh=load('timing76formal.json')
    u,uh=load('trial76pilot.json')
    v,vh=load('trial76formal.json')
    assert ph==d['pilot'] and uh==p['pilot']==v['trial'] and d['trial']==vh
    assert u['version']==v['version']==d['version'] and u['decision']==v['decision']==d['decision']
    assert p['strength']==64 and p['clocks']==[160,400,8]
    assert u['count']==4 and v['count']==288 and tuple(d['arms'])==NAMES
    assert d['times']==list(range(352,416,8)) and d['units']==len(d['blocks'])==len(v['records'])==576
    assert len({(b['index'],b['rank']) for b in d['blocks']})==576
    for b,rec in zip(d['blocks'],v['records']):
        assert (b['index'],b['rank'])==(rec['index'],rec['rank'])
        assert [a['used'] for a in b['arms']]==rec['counts']
        assert all(a['cap']==rec['quota'] for a in b['arms'])
    rows=[]
    for i,name in enumerate(NAMES):
        z,c=summarize([a['arms'][i] for a in d['blocks']])
        assert z==d['totals'][name]
        r=p['rules'][name]
        c.update(fit=sum(map(sum,r['n'])),above=sum(map(sum,r['positive'])))
        rows.append((LABEL[i],z,c))
    return rows,ph,dh


def render(root):
    rows,ph,dh=read(root)
    s=rows[0][1]
    fractions=lambda z:100*(z['f']-z['g'])/z['g']
    pct=lambda a,z: f"{100*a/z['g']:+.3f}%"
    lines=['# 把分裂推迟八步，预测收益会变高吗','',
           f"主比较沿用原打分器，开局至少走到第 32 步才有资格。即使预先知道八次的全部分数，保持原名单只换时点能比逐次选择多得 {100*(s['t']-s['g'])/s['g']:.3f}% 的预测净分。允许换名单后合计空间为 {fractions(s):.3f}%。只看当前数据、扣掉预估等待价值的规则实际改变了 {pct(s['online']-s['g'],s)}。",'',
           '这些数只衡量给定候选序列上的预测净分。后续分数有预测误差，预知未来会利用这种误差。不能按这个百分比推算真实梯度方差或成功率。','',
           '## 固定候选序列的最优值','',
           '每卡各自计算八次选择，再合计 576 个卡批。G 逐次选最高正分，T 保持 G 的入选开局、允许换时间，F 可换开局也可空位。前三列分数按百万计，百分比统一以该行 G 为分母。','',
           '|规则|G|T|F|只换时点 T−G|再换名单 F−T|合计 F−G|','|---|---:|---:|---:|---:|---:|---:|']
    for name,z,c in rows:
        lines.append(f"|{name}|{z['g']/1e6:.3f}|{z['t']/1e6:.3f}|{z['f']/1e6:.3f}|{pct(z['t']-z['g'],z)}|{pct(z['f']-z['t'],z)}|{pct(z['f']-z['g'],z)}|")
    lines+=['','固定每次实际使用量再求最优，分别记作 TF 和 FF。F−FF 含重分配名额和允许空位的影响。名额列为实际匹配条数，同分最优解的使用量可能不唯一。','',
            '|规则|容量|G 用量|F 用量|G 比 F 多用|G 满而 F 未满的卡批|TF−G|FF−TF|F−FF|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,z,c in rows:
        lines.append(f"|{name}|{z['cap']:,}|{z['used']:,}|{z['filled']:,}|{z['used']-z['filled']:+,}|{c['full_to_open']}|{pct(z['tf']-z['g'],z)}|{pct(z['ff']-z['tf'],z)}|{pct(z['f']-z['ff'],z)}|")
    lines+=['','## 只用当前信息的等待规则','',
            '用短测 8 个卡批拟合下一次相对其他候选的净分增益。每个开局在多个时点出现时分别计数。正式评估的前七次扣除估计的等待价值再排名，最后一次直接按原分排。各项变化仍用未扣除的净分结算，并除以八次 G 总分。','',
            '|规则|拟合记录|下次仍有增益|实际入选|前七次变化|末次变化|合计变化|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name,z,c in rows:
        lines.append(f"|{name}|{c['fit']:,}|{c['above']:,}|{z['deferred']:,}|{pct(z['early'],z)}|{pct(z['last'],z)}|{pct(z['online']-z['g'],z)}|")
    lines+=['','所有规则都保留 352 步前原有的入选记录，并从第 352 步起独立去重。同一道重置后形成新的开局，可以再次竞争。评分按原开局出生时的权重计算。逐次贪心选择与原始名单逐项相同。','',
            f'[预先登记的规则](FORK_TIMING_CN.md) · [四组实测](TRIAL_RESULT_CN.md) · [等待表 {ph[:8]}](timing76pilot.json) · [逐批汇总 {dh[:8]}](timing76formal.json)']
    return '\n'.join(lines)


if __name__=='__main__':
    print(render(Path(sys.argv[1])))
