from restart_noise import *
def test():
    assert list(CELLS)==['x97ns84','x97nr88','x97cs84','x97cr88']
    actors=[{'mean':torch.tensor([[j+1.]]),STD:torch.arange(1,9,dtype=torch.float32)+j} for j in range(2)]
    for k,(i,r) in CELLS.items():
        t=swap(k,actors)
        validate(t,swap(k,actors))
        y=t['actor_state_dict']
        assert y['mean'].item()==i+1 and identical(y[STD],actors[1-i][STD]*r)
        for col in ('mean',STD):
            y[col].add_(.01)
            try:
                validate(t,swap(k,actors))
            except AssertionError:
                t=swap(k,actors)
                y=t['actor_state_dict']
                continue
            raise AssertionError('edited parameter accepted')
        assert y['mean'].item()==i+1 and identical(y[STD],actors[1-i][STD]*r)
if __name__=='__main__':
    test()
    print('no-change, donor, rate and accidental edits verified')
