"""Changing the entropy coefficient cannot hide other configuration changes."""
from pathlib import Path
from tempfile import TemporaryDirectory

from warm_entropy import configuration
from warm_policy import entropy_for


def reject(f):
    try:
        f()
    except (ValueError,AssertionError):
        return
    raise AssertionError('configuration drift was ignored')


def check():
    for name in ('warmCheck','warmControl'):
        assert entropy_for(name)==.006
    for name in ('warmZeroCheck','warmZeroControl'):
        assert entropy_for(name)==0.
    reject(lambda:entropy_for('warmZeroContro1'))
    with TemporaryDirectory() as tmp:
        warm,zero=[Path(tmp)/s/'model_54000.pt' for s in ('first','second')]
        for model,entropy in [(warm,.006),(zero,0.)]:
            p=model.parent/'params'
            p.mkdir(parents=True)
            (p/'agent.yaml').write_text('algorithm:\n  entropy_coef: '+str(entropy)+'\n  gamma: 1.0\n')
            (p/'env.yaml').write_text('max: 350\nlog_dir: '+str(model.parent)+'\n')
        assert configuration(warm,zero)['zero']==0.
        reject(lambda:configuration(warm,warm))
        for key,old,new in [('agent','1.0','0.99'),('env','350','375'),('agent','0.0','0.006'),
                            ('env','log_dir:','  log_dir:'),('agent','0.0','0.0\n  entropy_coef: 0.0')]:
            path=zero.parent/'params'/(key+'.yaml')
            source=path.read_text()
            assert source.count(old)==1
            path.write_text(source.replace(old,new))
            reject(lambda:configuration(warm,zero))
            path.write_text(source)
    print('WARM_ENTROPY_OK')


if __name__=='__main__':
    check()
