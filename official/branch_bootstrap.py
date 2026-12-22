"""Close only the interrupted trajectory when copying inside a PPO rollout."""
import torch


@torch.inference_mode()
def truncate(alg,obs,dst,tick,period=8):
    """Bootstrap each dropped lane from its original, still live observation."""
    st=alg.storage
    assert not alg.critic.is_recurrent and 0<tick and period in (4,8,16) and tick%period==0
    assert st.num_transitions_per_env==32 and st.step==tick%32
    if st.step==0 or not len(dst):
        # The previous rollout already computed returns using its own bootstrap.
        return 0
    j=st.step-1
    torch._assert_async((st.dones[j,dst]==0).all(),'cannot overwrite a just-reset lane')
    v=alg.critic(obs)[dst]
    assert v.shape==st.rewards[j,dst].shape==(len(dst),1)
    torch._assert_async(torch.isfinite(v).all(),'nonfinite value at a roulette cutoff')
    # Only the learner's private reward/done tensors change. The simulator's
    # event flags, reward log, episode ledger and failure labels stay intact.
    st.rewards[j,dst]+=alg.gamma*v
    st.dones[j,dst]=1
    return len(dst)
