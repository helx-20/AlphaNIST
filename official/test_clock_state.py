"""Exercise the simulator bridge on CPU, including mutable input and previous-command history."""
from types import SimpleNamespace as Obj
from unittest.mock import patch
import sys
import torch
import clock_state as rs


def test(adapt):
    n=64
    use=torch.arange(n)
    slots=use%13
    zero=lambda width:torch.zeros(n,width)
    acc=Obj(reset_assets=['robot'],sampled_slots=slots)
    act={k:Obj(raw_actions=zero(a),processed_actions=zero(b))
         for k,a,b in [('arm_action',7,7),('gripper_action',1,2)]}
    cmd=Obj(**{k:Obj(torch=zero(9)) for k in ('position','velocity','effort')})
    robot=Obj(actuators=Obj(target_command=cmd))
    am=Obj(action=zero(8),prev_action=zero(8),get_term=act.get)
    h=Obj(_buffer=zero(35).view(n,5,7),_num_pushes=torch.ones(n,dtype=torch.long),_stack_dim_internal=1)
    raw=Obj(max_episode_length=350,num_envs=n,device='cpu',scene={'robot':robot},action_manager=am,
            observation_manager=Obj(_group_obs_term_history_buffer={'policy':{'a':h}}),
            episode_length_buf=torch.zeros(n,dtype=torch.long))
    p=Obj(mu=use.float()[:,None].repeat(1,15),warm=zero(13),friction=zero(42).view(n,14,3))
    val=zero(72)
    obs={'policy':zero(150),'perception':zero(2304)}
    target=Obj(raw=raw,acc=acc,physical=p,mode='control',seed=80)
    def set_state(env,states,ids,*args,**kw):
        val[ids]=states
    api=Obj(get_reset_state=lambda env,ids,*args:val[ids],set_reset_state=set_state)
    key='isaaclab_tasks.contrib.nist.utils'
    with patch.dict(sys.modules,{key:Obj(reset_state=api)}),patch.object(rs,'WIDTH',n),patch.object(rs,'SIZE',13),patch.object(rs,'CAPACITY',13):
        r=rs.Recovery(target,adapt)
        counter=0
        for t in range(32):
            r.remember(t,obs)
            obs['policy'][:,0]=t+1
            val[:,2]=t+1
            raw.action_manager.action[:,0]=t+1
            cmd.position.torch[:,0]=t+1
            h._buffer[:,0,1]=t+1
            age=r.age()
            old=slots.clone()
            done=torch.full((n,),t in (10,11,16,17,18,23,27,28,30,31))
            ids=use[done]
            raw.episode_length_buf+=1
            raw.episode_length_buf[ids]=0
            h._num_pushes+=1
            h._num_pushes[ids]=1
            unsafe=done&(t==10)
            if len(ids):
                slots[ids]=slots[ids].roll(4)
                api.set_reset_state(raw,zero(72),ids,acc.reset_assets,True)
                am.prev_action.zero_()
                am.action.zero_()
                obs['policy'].zero_()
                h._buffer.zero_()
                cmd.position.torch.zero_()
            r.complete(t+1,old,age,done,unsafe,obs,unsafe|(done&(t in (16,17,18,23))))
            if len(ids):
                used=r.bank.offset[ids]>0
                counter+=int(used.sum())
                j=ids[used]
                clock=11-r.bank.chosen[j]
                assert (r.bank.offset[j]==clock).all() and (val[j,2]==clock).all()
                assert (am.action[j,0]==clock).all() and (obs['policy'][j,0]==clock).all()
                assert (h._buffer[j,0,1]==clock).all() and (cmd.position.torch[j,0]==clock).all()
                assert (p.mu[j,0]==slots[j]).all() and (p.mu[ids[~used],0]==ids[~used]).all()
                assert (r.age()[ids]==0).all()
                if t==10:
                    assert not used.any()
        r.verify_dones(Obj(dones=r.ends.byte().unsqueeze(2)))
        try:
            r.verify_dones(Obj(dones=~r.ends))
        except RuntimeError:
            pass
        else:
            raise AssertionError('boundary check')
        result=r.end(32)
        assert counter==result['count']>0 and result['back_to_regular'] and api.set_reset_state is set_state
        assert result['unique']==13
        assert set(result['rows'][:,2].tolist())==({0,2,4,8} if adapt else {0,4})
    print('CLOCK_STATE_OK',adapt,counter)


if __name__=='__main__':
    test(False)
    test(True)
