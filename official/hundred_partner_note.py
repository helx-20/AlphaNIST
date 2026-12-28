"""Describe overlap on fixed tests, without interpreting a repeated trial as a counterfactual."""
import json,sys
from pathlib import Path
from dense_stage_note import TASKS,heading,row
from hundred_partner import digest

NAMES={'S':'84 千轮起点','P':'原库','M':'加一倍','MR':'加一倍并重开'}


def display(tag,label,r):
    n=r['eligible_failures']
    share=f'{100*r["repeat_share"]:.2f}%' if n else '—'
    row([tag,label,r['failures'],r['failures']-n,n,f'{r["other_failed"]:.1f}',
         f'{r["other_clean"]:.1f}',share,sum(r['one_failure']),sum(r['repeated_failures']),sum(r['all_failed'])])


def columns(col):
    heading([col,'推理噪声','失败总数','只测一次','可配对失败','两次都失败¹','另一次成功¹','重复比例','多测只败一次²','多测败至少两次²','其中每次都败²'])


def main(root,end,scale):
    name=f'hundredPartner{end}'+('' if scale else 'n')+'.json'
    rep=json.loads((root/name).read_bytes())
    assert rep['end']==end and rep['scaled']==scale
    for f,h in rep['sources'].items():
        assert digest(root/f)==h
    d=rep['rows']
    groups=[('0','原噪声')]+([('1','六成')] if scale else [])
    print(f'# 同一模型在同一初态的另一次试验中仍会失败吗？第 {end} 千轮\n')
    print('原库组使用常规训练库。加一倍组将训练初态总份数翻倍，增加的份数集中在历史上有成有败的初态。重开组还允许从训练中的安全失败前八步开始。评测均从五个测试库的初态开始，每组 102,400 局。同一模型同一档内，只比较同库、同任务、同一初态槽的不同试次。各模型之间的对照仍按[长训计划](LONG_RUN_CN.md)执行。\n')
    x=d['MR0']
    print(f'**加一倍并重开组**在原噪声下失败 {x["failures"]:,} 局。其中 {x["eligible_failures"]:,} 局有可比试次，'
          f'从同一初态的其他试次等概率选一次，平均还有 {x["other_failed"]:.1f} 局失败，占 {x["repeat_share"]:.2%}。'
          '这是已测样本内部的配对比例，未追加仿真。\n')
    if scale:
        y=d['MR1']
        print(f'只把这份模型的推理噪声降至六成后，失败总数从 {x["failures"]} 变为 {y["failures"]}。'
              f'其中两次都失败的折算数从 {x["other_failed"]:.1f} 变为 {y["other_failed"]:.1f}，'
              f'另一次成功的折算数从 {x["other_clean"]:.1f} 变为 {y["other_clean"]:.1f}，'
              f'只测一次的失败数从 {x["failures"]-x["eligible_failures"]} 变为 {y["failures"]-y["eligible_failures"]}。'
              '两档的失败名单可能不同，三项相减只分解总量差。\n')
    print('## 各组的失败局数\n')
    columns('训练数据')
    for j,noise in groups:
        for k,label in NAMES.items():
            display(label,noise,d[k+j])
    print('\n¹ 每个初态有 n 次试验、f 次失败。若 n 大于 1，先依次取每个失败，再等概率选另外一次，折算为 f(f−1)/(n−1) 局两次都失败、f(n−f)/(n−1) 局另一次成功。两项相加等于 f。重复比例以可配对的失败为分母。每个失败只计一票，试次多的槽不会按配对数重复计权。\n')
    print('² 末三列直接按该槽的失败次数归类，单位为失败局数。比如一个槽测四次、失败两次，末三列依次计 0、2、0 局，前面两次都失败只折算 2/3 局。单抽的 8,383 个初态不知道再测会如何。\n')
    print('## 加一倍并重开组分任务\n')
    columns('任务')
    for j,noise in groups:
        for t,v in zip(TASKS,d['MR'+j]['by_task'],strict=True):
            display(t,noise,v)
    print('\n## 只解决反复失败的初态还差多少\n')
    print('假设把所有至少失败两次的初态上的失败全部消除，其他结果完全不变。要让总失败不超过 102 局，还需从以下两类中再减少失败。\n')
    heading(['推理噪声','只测一次的失败','多测只败一次','合计剩余','还需减少'])
    for j,noise in groups:
        r=d['MR'+j]
        k=r['one_only']
        assert k==r['failures']-sum(r['repeated_failures'])
        row([noise,sum(r['singletons'][1:]),sum(r['one_failure']),k,max(k-102,0)])
    print('\n这个算例只对当前观测到的名单成立。真实高风险初态也可能只失败一次，训练时改进某一类还可能迁移到别处。配对结果无法单独识别动作噪声、接触求解或其他轨迹差异的因果影响。未用测试槽选择新的训练数据。')
    print(f'\n[分项数据]({name}) · [逐局复算](hundred_partner.py) · [枚举校验](test_hundred_partner.py)')


if __name__=='__main__':
    main(Path(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3])))
