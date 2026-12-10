"""
LAG side of track T1 (renders/lag_transfer/EXPERIMENT_PLAN.md): runs LAG's own SingleControlEnv('1/heading') (LAG's
code, unchanged) for n envs, each seeded seed + i as LAG seeds its env, either with fixed action sequences
(mode=openloop, common.open_loop_actions) or with a policy checkpoint (mode=policy actor=<actor_latest.pt>; LAG's own
PPOActor, deterministic). Records every decision and saves an npz.

    cd <LAG> && python <this file> mode=openloop seed=0 n=8 steps=1500 out=<.npz> [perturb=1e-9]
perturb=<fps>: after every decision set the wind (north, east, down) to +-<fps>, random sign per env and axis. JSBSim's
velocity state is read-only, so the wind is the closest writable input; 1e-9 ft/s is about 1e-12 of the airspeed. It
gives the LAG-vs-LAG floor (the same model against itself with a rounding-sized difference).
Run with LAG's folder as working directory; nothing of NeuralPlane is imported (except common.py, numpy only).
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())
sys.modules.setdefault('wandb', types.SimpleNamespace(agent=None))   # LAG's posture_reward imports it, unused here
import numpy as np  # noqa: E402
import common  # noqa: E402
from envs.JSBSim.envs.singlecontrol_env import SingleControlEnv  # noqa: E402
from envs.JSBSim.core.catalog import Catalog as c  # noqa: E402

opts = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
MODE, SEED, N, STEPS, OUT = opts.get('mode', 'openloop'), int(opts.get('seed', 0)), int(opts.get('n', 8)), \
    int(opts.get('steps', 1500)), opts['out']
EPS = float(opts.get('perturb', 0))
prng = np.random.default_rng(12345)
WIND = ('atmosphere/wind-north-fps', 'atmosphere/wind-east-fps', 'atmosphere/wind-down-fps')


def read(sim):
    jf = sim.jsbsim_exec
    g = jf.get_property_value
    return [g('position/lat-geod-rad'), g('position/long-gc-rad'), g('position/h-sl-ft'), g('attitude/phi-rad'),
            g('attitude/theta-rad'), g('attitude/psi-rad'), g('velocities/u-fps'), g('velocities/v-fps'),
            g('velocities/w-fps'), g('velocities/p-rad_sec'), g('velocities/q-rad_sec'), g('velocities/r-rad_sec'),
            sim.get_property_value(c.target_heading_deg), sim.get_property_value(c.target_altitude_ft),
            sim.get_property_value(c.target_velocities_u_mps), g('simulation/sim-time-sec'),
            g('fcs/elevator-pos-rad'), g('fcs/left-aileron-pos-rad'), g('fcs/rudder-pos-rad'),
            g('propulsion/engine/thrust-lbs'), g('accelerations/n-pilot-z-norm')]


def make_actor(env):
    import torch
    sys.path.insert(0, os.getcwd())
    from algorithms.ppo.ppo_actor import PPOActor
    args = types.SimpleNamespace(gain=0.01, hidden_size='128 128', act_hidden_size='128 128', activation_id=1,
                                 use_feature_normalization=True, use_recurrent_policy=True, recurrent_hidden_size=128,
                                 recurrent_hidden_layers=1, use_prior=False)
    actor = PPOActor(args, env.observation_space, env.action_space, device=torch.device('cpu'))
    actor.load_state_dict(torch.load(opts['actor'], map_location='cpu'))
    actor.eval()
    return actor


rec = {k: np.zeros((N, STEPS + 1) + s) for k, s in (('obs', (12,)), ('state', (len(common.STATE_KEYS),)))}
rec.update(reward=np.zeros((N, STEPS + 1)), done=np.zeros((N, STEPS + 1), bool), action=np.zeros((N, STEPS + 1, 4), np.int64))
for i in range(N):
    env = SingleControlEnv('1/heading')
    env.seed(SEED + i)
    obs = env.reset()
    sim = env.agents['A0100']
    rec['obs'][i, 0], rec['state'][i, 0] = obs[0], read(sim)
    if MODE == 'policy':
        import torch
        actor = make_actor(env) if i == 0 else actor
        rnn = np.zeros((1, 1, 128), dtype=np.float32)
        mask = np.ones((1, 1), dtype=np.float32)
    else:
        seq = common.open_loop_actions(SEED, i, STEPS)
    for t in range(STEPS):
        if MODE == 'policy':
            with torch.no_grad():
                a, _, rnn = actor(obs, rnn, mask, deterministic=True)
            a = a.numpy().astype(np.int64)
            rnn = rnn.numpy()
        else:
            a = seq[t][None]
        obs, rew, done, info = env.step(a)
        if EPS:
            for k, sg in zip(WIND, prng.choice([-1.0, 1.0], size=3)):
                sim.jsbsim_exec.set_property_value(k, EPS * sg)
        d = bool(np.all(done))
        rec['action'][i, t + 1] = a[0]
        rec['reward'][i, t + 1], rec['done'][i, t + 1] = float(np.ravel(rew)[0]), d
        rec['state'][i, t + 1] = read(sim)           # before a restart: the state the step ended in
        if d:
            obs = env.reset()
            sim = env.agents['A0100']
            if MODE == 'policy':
                rnn = np.zeros((1, 1, 128), dtype=np.float32)
        rec['obs'][i, t + 1] = obs[0]
    env.close()
    print(f'env {i}: {int(rec["done"][i].sum())} episodes ended in {STEPS} decisions', flush=True)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savez_compressed(OUT, keys=np.array(common.STATE_KEYS), **rec)
print('saved', OUT)
