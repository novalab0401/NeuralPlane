"""
Do whole BVR fights play out the same on NeuralPlane's F-16 and on LAG's JSBSim F-16?

The same fights (same starting states, same seed) are flown twice through BVREnv, once per aircraft model, with the
same pilots on both. Everything else (missiles, radar, controller, rewards) is the same code.
    python renders/lag_transfer/scripts/compare_fights.py <config> <pilot> [--fights N] [key=value ...]
pilot: rule    both sides fly at each other and launch inside a range drawn per fight (reacts to what happens)
       tactic  as rule, but beams an incoming missile and cranks 60 deg while its own missile flies
       random  both sides follow one fixed random sequence of choices, the same on both aircraft models
       <experiment>/<episode>   a trained BVR policy (deterministic) flies the aircraft it flew in training: both with
                                opponent: self, red only with opponent: scripted (bvr_dodge; blue then follows the rule)
key=value pairs override the config for the NeuralPlane side (e.g. engine_model=nlplant aero_correction=null).
--twin nlplant|jsbsim flies the same aircraft model twice instead, the second time with every starting speed 0.5 ft/s
higher: how far identical models drift apart from a tiny difference, i.e. the best agreement there can be.
Prints how often the two agree (who won, which missiles hit, when) and how far apart the aircraft drift, and draws
the first fights of each (compare_fights_<pilot>.png).
--acmi K also writes the first K fights for Tacview into renders/lag_transfer/acmi/ (or --acmi-dir): one file per fight
with both simulations overlaid (<config>_<pilot>_fight<k>.acmi; first run red/blue, second run orange/violet, call
signs carry the simulation's name), and one file per simulation (..._fight<k>_<name>.acmi).
--video K replays the first K fights as mp4 into the same folder (<...>_fight<k>.mp4, --video-speed x real time, 10).
--plot3d K draws the first K fights as 3D trajectories of both simulations overlaid, into renders/lag_transfer/plot3d/
(or --plot3d-dir): <config>_<pilot>_fight<k>.png for reports and .html (plotly, rotate / hover / hide a simulation;
plotly.min.js is written once next to them). See traj3d.py for the encoding.
"""
import argparse
import glob
import math
import os
import sys
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from envs.bvr_env import BVREnv, MissileModel, _ControlPolicyArgs  # noqa: E402
from algorithms.ppo.ppo_actor import PPOActor  # noqa: E402

for f in ('Regular', 'Bold'):
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{f}.ttc')
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
TEAM = ('#eb6834', '#2a78d6')
OUTCOME = {1: 'red wins', 2: 'blue wins', 3: 'both lost', 4: 'draw'}


def sticky_choices(probs, nvec, prev, stick):
    """Deterministic choices of a multi-discrete policy from its probabilities (n, sum(nvec)), with decision
    commitment: for the heading, climb and speed choices (not launch), the previous choice is kept unless the best
    option is more than `stick` more probable than it. stick 0 = plain argmax (the policy's deterministic action)."""
    out, i = [], 0
    for h, n in enumerate(nvec):
        q = probs[:, i:i + n]
        best = q.argmax(-1)
        if stick > 0 and prev is not None and h < 3:
            keep = q.gather(1, prev[:, h:h + 1]).squeeze(1) >= q.gather(1, best[:, None]).squeeze(1) - stick
            best = torch.where(keep, prev[:, h], best)
        out.append(best)
        i += n
    return torch.stack(out, -1)


def make_pilot(spec, env, seed, stick=0.0, quantize=None):
    if spec == 'rule':
        return lambda obs, t: env.scripted_action()
    if spec == 'tactic':
        cfg = env.config
        H = lambda deg: cfg.heading_offsets_deg.index(deg)
        C = lambda deg: cfg.climb_angles_deg.index(deg)

        def tactic(obs, t):
            """Reacts like a simple BVR pilot: beam an incoming missile (90 deg off it, descending, fast), crank 60 deg
            while its own missile flies, otherwise pursue; launches inside the drawn launch range."""
            a = env.scripted_action()
            warned, guiding = obs[:, 21] > 0.5, obs[:, 28] > 0.5
            side = torch.where(obs[:, 11] >= 0, 1, -1)              # keep the enemy on the side it already is
            beam = torch.where(side > 0, H(-90), H(90))
            crank = torch.where(side > 0, H(-60), H(60))
            a[:, 0] = torch.where(warned, beam, torch.where(guiding, crank, a[:, 0]))
            a[:, 1] = torch.where(warned, torch.full_like(a[:, 1], C(-10)), a[:, 1])
            a[:, 2] = torch.where(guiding & ~warned, torch.full_like(a[:, 2], 1), a[:, 2])
            return a
        return tactic
    if spec == 'random':
        g = torch.Generator().manual_seed(seed)
        seq = [torch.stack([torch.randint(0, int(k), (env.n,), generator=g) for k in env.action_space.nvec], -1) for _ in range(400)]
        return lambda obs, t: seq[t]
    exp, ep = spec.split('/')
    runs = sorted(glob.glob(f'{ROOT}/scripts/runs/*_BVR_*_ppo_{exp}'))
    actor = PPOActor(_ControlPolicyArgs(), env.observation_space, env.action_space, device=torch.device('cpu'))
    actor.load_state_dict(torch.load(f'{runs[-1]}/episode_{ep}/actor_latest.pt', map_location='cpu'))
    actor.eval()
    state = dict(rnn=torch.zeros((len(env.learner), 1, 128)), prev=None)
    nvec = env.action_space.nvec.tolist() if hasattr(env.action_space, 'nvec') else None   # None: continuous commands

    def act(obs, t):
        with torch.no_grad():
            if not stick or env.continuous:
                a, _, state['rnn'] = actor(obs, state['rnn'], torch.ones((len(obs), 1)), deterministic=True)
                if env.continuous and quantize:
                    # round the heading / climb / speed command to a grid (deg, deg, ft/s), in the action's own units
                    a = a.clamp(-1, 1)
                    span = torch.tensor([180.0, max(abs(c) for c in env.config.climb_angles_deg), float(env.speeds.max() - env.speeds.min()) / 2])
                    step = torch.tensor(quantize, dtype=torch.float32) / span
                    a[:, :3] = torch.round(a[:, :3] / step) * step
                return a if env.continuous else a.long()
            x = actor.base(obs)
            x, state['rnn'] = actor.rnn(x, state['rnn'], torch.ones((len(obs), 1)))
            a = sticky_choices(actor.act.get_probs(x), nvec, state['prev'], stick)
            state['prev'] = a
            return a
    return act


def fight(kind, args, overrides, nudge=0.0, device='cpu'):
    o = dict(aircraft_model=kind, controller='fcs')
    if '/' not in args.pilot:           # scripted pilots fly both sides; a trained policy keeps the config's opponent
        o['opponent'] = 'self'
    if kind == 'nlplant':
        o.update(overrides)
    if nudge:
        from envs.utils.utils import parse_config
        lo, hi = parse_config(args.config).init_vt_fps
        o['init_vt_fps'] = [lo + nudge, hi + nudge]
    env = BVREnv(num_envs=args.fights, config=args.config, random_seed=args.seed, device=device, overrides=o)
    env.reset()
    n_rec = min(max(args.acmi, args.plot3d, args.video), args.fights)
    if n_rec:
        env.record, env.record_envs, env.trace = True, list(range(n_rec)), []
    q = getattr(args, 'quantize', None)
    pilot = make_pilot(args.pilot, env, args.seed, getattr(args, 'stick', 0.0), [float(x) for x in q.split(',')] if q else None)
    E, M = args.fights, env.M
    done = torch.zeros(E, dtype=torch.bool)
    result = dict(outcome=torch.zeros(E, dtype=torch.long), end=torch.zeros(E), launch=torch.full((2 * E, M), float('nan')),
                  missile=torch.zeros((2 * E, M), dtype=torch.long), track=[])
    for t in range(int(env.config.max_time) + 1):
        if done.all():
            break
        obs = env._obs()[env.learner].cpu()          # pilots and the bookkeeping below work on the CPU
        before = env.used.clone().cpu()
        status_before = env.missiles.status.clone().cpu()
        env.step(pilot(obs, t).to(env.device))
        live = ~done.repeat_interleave(2)
        used, mstatus, env_t, outcome = env.used.cpu(), env.missiles.status.cpu(), env.t.cpu(), env.outcome.cpu()
        # launches and missile results of the first fight in each env
        newly = (used > before) & live
        for row in newly.nonzero().squeeze(-1).tolist():
            result['launch'][row, int(used[row]) - 1] = float(env_t[row // 2])
        ended_m = (status_before == MissileModel.LAUNCHED) & (mstatus != MissileModel.LAUNCHED)
        for slot in ended_m.nonzero().squeeze(-1).tolist():
            row = slot // M
            if live[row]:
                result['missile'][row, slot % M] = int(mstatus[slot])
        result['track'].append(torch.where(done.repeat_interleave(2)[:, None], torch.full((2 * E, 3), float('nan')), env._pos_si().cpu()).clone())
        ended = (outcome != 0) & ~done
        result['outcome'][ended] = outcome[ended]
        result['end'][ended] = float(t + 1)        # seconds (one decision per second); env.t is already reset here
        # a fight that ended restarts inside the env; the restart's first state is already in the track, so cut it
        if ended.any():
            result['track'][-1][ended.repeat_interleave(2)] = float('nan')
        done |= ended
    result['track'] = torch.stack(result['track'])
    result['trace'] = env.trace if n_rec else None
    return result


def _q(x, q):
    """Quantile over the finite entries (aircraft still flying in both runs); nan if none."""
    x = x[torch.isfinite(x)]
    return torch.quantile(x, q).item() if len(x) else float('nan')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('pilot')
    p.add_argument('--fights', type=int, default=100)
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--twin', default=None)
    p.add_argument('--nudge', type=float, default=0.5, help='--twin: how much faster (ft/s) the second run starts')
    p.add_argument('--twin-device', default='cpu', help='--twin: device of the second run (cuda: the same model with GPU arithmetic; with --nudge 0, a twin that differs only by rounding)')
    p.add_argument('--acmi', type=int, default=0, help='write the first K fights for Tacview')
    p.add_argument('--acmi-dir', default=os.path.join(os.path.dirname(HERE), 'acmi'))
    p.add_argument('--plot3d', type=int, default=0, help='draw the first K fights as 3D trajectories (png + html)')
    p.add_argument('--plot3d-dir', default=os.path.join(os.path.dirname(HERE), 'plot3d'))
    p.add_argument('--video', type=int, default=0, help='replay the first K fights as mp4 (both simulations overlaid)')
    p.add_argument('--video-speed', type=float, default=10.0, help='times real time')
    p.add_argument('--stick', type=float, default=0.0, help='trained policy: decision commitment margin (0 = off)')
    p.add_argument('--quantize', default=None, help='continuous policy: round its heading, climb, speed command to this grid, "h,c,v" in deg, deg, ft/s (e.g. 5,1,10)')
    p.add_argument('--out-dir', default=None, help='where the .txt/.png and (unless set) acmi / plot3d go; default renders/lag_transfer')
    args, rest = p.parse_known_args()
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        if args.acmi_dir == p.get_default('acmi_dir'):
            args.acmi_dir = os.path.join(args.out_dir, 'acmi')
        if args.plot3d_dir == p.get_default('plot3d_dir'):
            args.plot3d_dir = os.path.join(args.out_dir, 'plot3d')
    overrides = {k: yaml.safe_load(v) for k, v in (x.split('=', 1) for x in rest if '=' in x)}
    if args.twin:
        a, b = fight(args.twin, args, overrides), fight(args.twin, args, overrides, nudge=args.nudge, device=args.twin_device)
    else:
        a, b = fight('nlplant', args, overrides), fight('jsbsim', args, overrides)
    E = args.fights
    same_outcome = (a['outcome'] == b['outcome']).float().mean()
    fired = ~torch.isnan(a['launch']) | ~torch.isnan(b['launch'])
    both_fired = ~torch.isnan(a['launch']) & ~torch.isnan(b['launch'])
    dt_launch = (a['launch'] - b['launch'])[both_fired].abs()
    same_missile = (a['missile'] == b['missile'])[both_fired].float().mean() if both_fired.any() else torch.tensor(float('nan'))
    T = min(len(a['track']), len(b['track']))
    gap = (a['track'][:T] - b['track'][:T]).norm(dim=-1) / 1000                  # km, (T, 2E)
    what = f"twin test: {args.twin} vs {args.twin} started {args.nudge:g} ft/s faster" if args.twin else f"NeuralPlane vs LAG; NeuralPlane overrides: {overrides or 'none'}"
    lines = [f"{args.config}, pilot {args.pilot}, {E} fights, seed {args.seed}; {what}",
             f"same outcome (who won / draw): {same_outcome * 100:.0f}%",
             f"launches: NeuralPlane {int((~torch.isnan(a['launch'])).sum())}, LAG {int((~torch.isnan(b['launch'])).sum())}; "
             f"fired in both {int(both_fired.sum())} of {int(fired.sum())}; launch-time difference median {dt_launch.median() if len(dt_launch) else float('nan'):.1f} s, "
             f"90th pct {dt_launch.quantile(0.9) if len(dt_launch) else float('nan'):.1f} s",
             f"missiles fired in both with the same result (hit / miss): {same_missile * 100:.0f}%",
             "aircraft position difference (km), median over aircraft still flying in both, at " +
             ', '.join(f"{s} s {torch.nanmedian(gap[s]).item():.2f}" for s in (30, 60, 90, 120, 180) if s < T),
             "  90th percentile / largest over aircraft: " +
             ', '.join(f"{s} s {_q(gap[s], 0.9):.2f} / {_q(gap[s], 1.0):.2f}" for s in (30, 60, 90, 120, 180) if s < T),
             '', f"{'outcome':>12s} {'NeuralPlane':>12s} {'LAG':>6s}"]
    for code, name in OUTCOME.items():
        lines.append(f"{name:>12s} {int((a['outcome'] == code).sum()):12d} {int((b['outcome'] == code).sum()):6d}")
    lines.append(f"{'not ended':>12s} {int((a['outcome'] == 0).sum()):12d} {int((b['outcome'] == 0).sum()):6d}")
    text = '\n'.join(lines)
    print(text)
    out = args.out_dir or os.path.dirname(HERE)
    tag = (f"{args.config}_{args.pilot.replace('/', '-')}" + (f"_stick{args.stick:g}" if args.stick else '') + (f"_q{args.quantize.replace(',', '-')}" if args.quantize else '') + (f'_twin-{args.twin}' if args.twin else '') + (f'-{args.nudge:g}fps' if args.twin and args.nudge != 0.5 else '') + (f'-{args.twin_device}' if args.twin and args.twin_device != 'cpu' else '')
           + ('_uncorrected' if overrides.get('engine_model') == 'nlplant' else ''))
    with open(os.path.join(out, f'compare_fights_{tag}.txt'), 'w') as f:
        f.write(text + '\n')

    if args.twin:
        names = (args.twin, f'{args.twin}+{args.nudge:g}fps')
    else:
        names = (overrides.get('aircraft_model', 'nlplant'), 'LAG-JSBSim')
    if args.acmi:
        import acmi
        os.makedirs(args.acmi_dir, exist_ok=True)
        written = []
        for k in range(min(args.acmi, E)):
            runs = [dict(label=nm, k=k, frames=acmi.cut_first_fight(res['trace'], k)) for nm, res in zip(names, (a, b))]
            stem = os.path.join(args.acmi_dir, f"{tag}_fight{k}")
            title = f"{args.config} fight {k}, pilot {args.pilot}: {names[0]} (red/blue) vs {names[1]} (orange/violet)"
            comments = (f"outcome {names[0]}: {OUTCOME.get(int(a['outcome'][k]), '-')} at {a['end'][k]:.0f} s; "
                        f"{names[1]}: {OUTCOME.get(int(b['outcome'][k]), '-')} at {b['end'][k]:.0f} s")
            written.append(acmi.write(stem + '.acmi', runs, title, comments))
            for run in runs:
                acmi.write(stem + f"_{run['label']}.acmi", [run], title, comments)
        print(f"Tacview files: {len(written)} overlaid fights in {args.acmi_dir} (e.g. {os.path.basename(written[0])})")

    if args.plot3d:
        import acmi
        import traj3d
        import importlib.util
        has_plotly = importlib.util.find_spec('plotly') is not None
        os.makedirs(args.plot3d_dir, exist_ok=True)
        for k in range(min(args.plot3d, E)):
            runs = [dict(label=nm, k=k, frames=acmi.cut_first_fight(res['trace'], k)) for nm, res in zip(names, (a, b))]
            stem = os.path.join(args.plot3d_dir, f"{tag}_fight{k}")
            title = f"교전 {k}: {names[0]} (실선) vs {names[1]} (점선) · {args.config}, 조종사 {args.pilot}"
            subtitle = (f"결과 {names[0]}: {OUTCOME.get(int(a['outcome'][k]), '-')} ({a['end'][k]:.0f} s) · "
                        f"{names[1]}: {OUTCOME.get(int(b['outcome'][k]), '-')} ({b['end'][k]:.0f} s)")
            traj3d.plot_png(stem + '.png', runs, title, subtitle)
            if has_plotly:
                traj3d.plot_html(stem + '.html', runs, title, subtitle)
        print(f"3D plots: {min(args.plot3d, E)} fights in {args.plot3d_dir} (e.g. {tag}_fight0.png"
              + (" / .html)" if has_plotly else "; no .html: pip install plotly)"))

    if args.video:
        import acmi
        import traj3d
        os.makedirs(args.plot3d_dir, exist_ok=True)
        for k in range(min(args.video, E)):
            runs = [dict(label=nm, k=k, frames=acmi.cut_first_fight(res['trace'], k)) for nm, res in zip(names, (a, b))]
            title = f"교전 {k}: {names[0]} (실선) vs {names[1]} (점선) · {args.config}, 조종사 {args.pilot}"
            subtitle = (f"결과 {names[0]}: {OUTCOME.get(int(a['outcome'][k]), '-')} ({a['end'][k]:.0f} s) · "
                        f"{names[1]}: {OUTCOME.get(int(b['outcome'][k]), '-')} ({b['end'][k]:.0f} s)")
            out_v = traj3d.plot_video(os.path.join(args.plot3d_dir, f"{tag}_fight{k}.mp4"), runs, title, subtitle,
                                      speed=args.video_speed)
            print(f"video: {out_v}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), facecolor=SURFACE)
    for k, ax in enumerate(axes.flat):
        if k >= E:
            ax.set_visible(False)
            continue
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(AXIS)
        ra, rb = OUTCOME.get(int(a['outcome'][k]), '-'), OUTCOME.get(int(b['outcome'][k]), '-')
        ax.set_title(f"교전 {k}: NeuralPlane {ra} ({a['end'][k]:.0f}s) / LAG {rb} ({b['end'][k]:.0f}s)", loc='left', fontsize=10, color=INK, fontweight='bold')
        for team in range(2):
            row = 2 * k + team
            for res, style, label in ((a, '-', 'NeuralPlane'), (b, (0, (4, 2)), 'LAG')):
                tr = res['track'][:, row] / 1000
                ax.plot(tr[:, 1], tr[:, 0], color=TEAM[team], linestyle=style, linewidth=1.8,
                        label=f"{'빨강' if team == 0 else '파랑'} · {label}" if k == 0 else None)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('동쪽 (km)', fontsize=8.5, color=INK2)
        ax.set_ylabel('북쪽 (km)', fontsize=8.5, color=INK2)
    axes.flat[0].legend(fontsize=8, frameon=False, labelcolor=INK2)
    fig.suptitle(f"같은 교전을 두 기체로: 실선 = NeuralPlane F-16, 점선 = LAG F-16 ({args.config}, 조종사 {args.pilot})",
                 x=0.012, ha='left', fontsize=13, color=INK, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, f'compare_fights_{tag}.png'), dpi=130, facecolor=SURFACE)


if __name__ == '__main__':
    main()
