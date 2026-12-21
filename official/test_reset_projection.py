"""Reset proposal math on a hand-checkable catalog with repeated starts and cutoff ties."""
import torch
from adaptive_reset import high_risk
from reset_projection import designs,project
from rolling_rank import SCORES


def test():
    cells=torch.arange(50)%5
    slots=torch.arange(50).repeat(2)
    # Highest slot per task is twice as long. Among failures exactly half
    # are from this group. Both starts on the same slot share the same fate.
    hi=slots>=45
    age=10+10*hi.long()
    unsafe=hi|(slots<5)
    timeout=(slots>=5)&(slots<10)
    _,high=high_risk(cells,torch.arange(50).float())
    _,tied=high_risk(cells,torch.zeros(50))
    result=project(cells,slots,age,unsafe,timeout,dict(binary=tied,safety=high,equal=high))
    assert result['observed']==dict(safety=20,timeout=10,any=30)
    assert result['safety_recall_change_pp']['equal_minus_safety']['interval']==[0.,0.]
    group=result['models']['safety']
    assert group['high']['safety']==dict(hits=10,unique_slots=5,fraction=.5)
    assert group['high']['timeout']['hits']==0
    for tag,f,g in [('20',2.,8/9),('55',5.5,.5)]:
        row=group['proposals'][tag]
        assert abs(row['high_mass_q']-int(tag)/100)<1e-9
        assert abs(row['cost_ratio']-(2*f+9*g)/11)<1e-9
        assert abs(row['safety']['raw_ratio']['mean']-(f+g)/2)<1e-9
        assert abs(row['safety']['second_ratio']['mean']-(1/f+1/g)/2)<1e-9
        assert abs(row['safety']['raw_per_step_ratio']-(f+g)*11/(2*(2*f+9*g)))<1e-9
        r=(1/f+1/g)/2
        cost=(2*f+9*g)/11
        assert abs(row['safety']['cost_times_second_ratio']-r*cost)<1e-9
        assert abs(row['safety']['iid_variance_ratio_at_equal_cost']-cost*(r-.2)/.8)<1e-9
        flat=result['models']['binary']['proposals'][tag]
        assert abs(flat['any']['iid_variance_ratio_at_equal_cost']-1)<1e-9
        assert abs(row['any']['second_ratio']['mean']-(1/f+2/g)/3)<1e-9
        assert abs(row['timeout']['second_ratio']['mean']-1/g)<1e-9
        assert abs(result['models']['binary']['proposals'][tag]['any']['raw_per_step_ratio']-1)<1e-9
    for key,m,meta in designs(cells,tied):
        # Every slot ties. The high proposal distributes mass uniformly.
        torch.testing.assert_close(m,torch.ones_like(m))
        assert abs(meta['reset_relative_ess']-1)<1e-9
    assert tuple(result['models'])==SCORES


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    print('PASS')
