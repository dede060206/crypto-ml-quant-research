import numpy as np
import pandas as pd
from evaluation.allocation import allocate
from evaluation.timing_placebo import rotations
from evaluation.stopping import fit, exit_stage


def test_placebo_matches_brute_force_compounding():
    mask = np.array([1., 0, 0, 1, 0, 0, 0])
    returns = np.array([-.1, .2, -.3, .4, -.5, .6, -.2])
    direct = [np.prod(1 + .1*np.roll(returns,-k)[mask.astype(bool)])-1 for k in range(len(mask))]
    np.testing.assert_allclose(rotations(mask,returns), direct, atol=1e-12)


def test_cvar_constraint_binds_and_cash_allowed():
    returns = np.zeros((100,3))
    returns[:5,0] = -.1
    weights = allocate(returns, np.array([.01,-.01,.3]), np.array([True,True,False]))
    np.testing.assert_allclose(weights, [.05,0.,0.], atol=1e-8)


def test_backward_induction_sees_value_of_second_stage_exit():
    frame = pd.DataFrame(dict(net1=[0.]*20,net2=[.4]*20,net3=[-.1]*20,state1=[1]*20,state2=[0]*20))
    policy = fit(frame)
    assert exit_stage(policy,frame.iloc[0]) == 2
