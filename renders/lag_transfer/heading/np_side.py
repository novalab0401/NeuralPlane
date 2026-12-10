"""
NeuralPlane side of track T1: envs/lag_heading_env.py (LAG's HeadingTask on the lag_f16 port) for n envs in one batch,
rng 'numpy' seeded seed + i (the same starts and targets as lag_side.py), with the same fixed action sequences
(mode=openloop) or a policy checkpoint (mode=policy actor=<actor_latest.pt>; NeuralPlane's PPOActor, deterministic).
Records what lag_side.py records and saves an npz.

    python renders/lag_transfer/heading/np_side.py mode=openloop seed=0 n=8 steps=1500 device=cpu out=<.npz> [perturb=1e-12]
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import common  # noqa: E402
from envs.lag_heading_env import LAGHeadingEnv  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
MODE, SEED, N, STEPS, OUT = opts.get('mode', 'openloop'), int(opts.get('seed', 0)), int(opts.get('n', 8)), \
    int(opts.get('steps', 1500)), opts['out']
DEV = opts.get('device', 'cpu')
# perturb=<eps>: after every decision multiply the inertial velocity (the integrator's state) by 1 +- eps, random sign
# per env and axis: an artificial rounding difference, for the sensitivity test (the same model against itself)
EPS = float(opts.get('perturb', 0))
prng = np.random.default_rng(12345)

env = LAGHeadingEnv(num_envs=N, random_seed=SEED, device=DEV, overrides={'rng': 'numpy'})


def read():
    s, b = env.sim, env.sim.bus
    L = s.loc
    cols = [L['lat'], L['lon'], L['alt'], b.get('attitude/phi-rad'), b.get('attitude/theta-rad'),
            b.get('attitude/psi-rad'), s.uvw[:, 0], s.uvw[:, 1], s.uvw[:, 2], s.pqr[:, 0], s.pqr[:, 1], s.pqr[:, 2],
            env.target_heading, env.target_alt_ft, env.target_u_mps, env.sim_time, b.get('fcs/elevator-pos-rad'),
            b.get('fcs/left-aileron-pos-rad'), b.get('fcs/rudder-pos-rad'), s.thrust, b.get('accelerations/n-pilot-z-norm')]
    return torch.stack([c.double() for c in cols], -1).cpu().numpy()


rec = {k: np.zeros((N, STEPS + 1) + s) for k, s in (('obs', (12,)), ('state', (len(common.STATE_KEYS),)))}
rec.update(reward=np.zeros((N, STEPS + 1)), done=np.zeros((N, STEPS + 1), bool), action=np.zeros((N, STEPS + 1, 4), np.int64))
env.reset()
rec['obs'][:, 0], rec['state'][:, 0] = env.obs64.cpu().numpy(), read()
if MODE == 'policy':
    sys.path.insert(0, os.path.join(ROOT, 'renders', 'lag_transfer', 'scripts'))
    from algorithms.ppo.ppo_actor import PPOActor
    args = types.SimpleNamespace(gain=0.01, hidden_size='128 128', act_hidden_size='128 128', activation_id=1,
                                 use_feature_normalization=True, use_recurrent_policy=True, recurrent_hidden_size=128,
                                 recurrent_hidden_layers=1, use_prior=False)
    actor = PPOActor(args, env.observation_space, env.action_space, device=torch.device('cpu'))
    actor.load_state_dict(torch.load(opts['actor'], map_location='cpu'))
    actor.eval()
    rnn = np.zeros((N, 1, 128), dtype=np.float32)
    mask = np.ones((N, 1), dtype=np.float32)
else:
    seqs = np.stack([common.open_loop_actions(SEED, i, STEPS) for i in range(N)], 1)       # (T, N, 4)
obs64 = env.obs64.cpu().numpy()
for t in range(STEPS):
    if MODE == 'policy':
        a = []
        with torch.no_grad():
            # one env at a time, batch 1 as in LAG, so the network sees the same shapes
            for i in range(N):
                ai, _, ri = actor(obs64[i:i + 1], rnn[i:i + 1], mask[i:i + 1], deterministic=True)
                a.append(ai.numpy().astype(np.int64)[0])
                rnn[i] = ri.numpy()[0]
        a = np.stack(a)
    else:
        a = seqs[t]
    _, rew, done, *_ = env.step(torch.tensor(a))
    if EPS:
        sgn = torch.as_tensor(prng.choice([-1.0, 1.0], size=(N, 3)), dtype=env.sim.v_i.dtype, device=env.sim.v_i.device)
        env.sim.v_i = env.sim.v_i * (1 + EPS * sgn)
    st = read()
    # read() after step() shows the restarted aircraft for envs that ended; LAG side records the state the step ended
    # in. Keep the last state before the restart instead (stored by the env? no): flag them and compare only obs there.
    d = done.cpu().numpy()
    rec['action'][:, t + 1] = a
    rec['reward'][:, t + 1], rec['done'][:, t + 1] = rew.double().cpu().numpy(), d
    rec['state'][:, t + 1] = st
    obs64 = env.obs64.cpu().numpy()
    rec['obs'][:, t + 1] = obs64
    if MODE == 'policy' and d.any():
        rnn[d] = 0.0
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savez_compressed(OUT, keys=np.array(common.STATE_KEYS), **rec)
print('saved', OUT, '; episodes ended:', rec['done'].sum(1).astype(int).tolist())
