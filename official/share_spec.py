"""Locked methods, seed cohorts and reset laws for the post-screening comparison."""
from hashlib import sha256
from pathlib import Path

PLAN='cb9cd4ce49a2dca1bdc1f2899a6c09cb066611ae2cb6467679cd4c0ecf8d18c7'
FAILED='2fe210b7b6719b9daf321170b8fba79d0845c6c777987177df5ec2567ef8c0e4'
EXPLORE='0f503d11deaa6379fb9e46113da13b79ce2571a3e4c379a1f75312c542c5cf17'
CONTROL='flatplain'
EARLIER='flowplain'
ORDER=('histplain','quarterplain','rampplain')
SHARES={'quarterplain':(.25,.25,.25),'rampplain':(.125,.25,.5)}
TABLE={
    'flatplain':'1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e',
    'histplain':'93ce584f7d152845e0eb374610c93a145f9cc8117eeec7f4b8b9916f343f4e55',
    'quarterplain':'0872801519e6da68a082de807cf962a370eb7a8810137972298377b383aa79af',
    'rampplain':'c00c8b789bb0af660fd6652a4ecc586217059d2968358a4e78589cb8ed05acd9'}
RATIO={
    'flatplain':'b628624eed2bdb37f3b2046ae9031d0f23df329329e0103e4e9b1d17f7f54755',
    'histplain':'b6c76a3ba8037ba794a197dad8c96d61888c0130ee5b23d7b2a9e8d08cdbffc8',
    'quarterplain':'ccbaf902c5ebdd26907ac2d28c2ffc735c29c3306a7097e0dec19f8524d5a22b',
    'rampplain':'d533dd76f0518b90eab66a21a0cdccc7231869d07bdeb682863ec3cbe4b72a42'}
PILOT=200
SCREEN=(142,144)
ROUNDS=((202,204),(206,208))
FRESH=sum(ROUNDS,())
AGES=(57000,58000,59000)
assert set(TABLE)==set(RATIO)==set(ORDER)|{CONTROL}
assert tuple(SHARES)==ORDER[1:] and all(2*a+2*b+c==1.25 for a,b,c in SHARES.values())


def validated(folder):
    for name,expected in [('SHARE_CN.md',PLAN),('replicaRound1.json',FAILED),('exploreCondition63.json',EXPLORE)]:
        assert sha256((Path(folder)/name).read_bytes()).hexdigest()==expected,name


def family(name):
    assert name in TABLE
    return 'refresh' if name in SHARES else 'history'


def legal_seeds(name):
    assert name in TABLE
    return (*SCREEN,*FRESH) if name in SHARES else FRESH


def identify(name,first,n):
    assert name in TABLE and type(first) is int and type(n) is int
    assert (first,n)==(PILOT,36) or (first in legal_seeds(name) and n==5000)
    return f'Search{name.capitalize()}S{first}U{n}'


def choose(net):
    """Use integer counts. Python max preserves the predeclared order on exact ties."""
    assert set(net)==set(ORDER)
    for counts in net.values():
        assert len(counts)==len(SCREEN) and all(type(v) is int and abs(v)<=102400 for v in counts)
    best=max(ORDER,key=lambda k:sum(net[k]))
    return best if sum(net[best])>0 else None
