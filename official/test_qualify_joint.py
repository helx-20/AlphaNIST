from qualify_joint import decide


if __name__=='__main__':
    assert decide(100,21,100,50,10,5,10)['accepted']
    for i in (1,3,4,6):
        z=[100,21,100,50,10,5,10]
        z[i]-=1
        assert not decide(*z)['accepted']
    assert not decide(10,5,1,0,0,1,3)['accepted']
    print('PASS')
