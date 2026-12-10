"""
Pre-test for the supervised fire-control idea (Han et al. 2026, RA-L 11(2) 1138, "Supervision-Enhanced DRL for Hybrid
Action in BVR Engagement"; WORKLOG section 19): from the shooter's observation at the moment of launch, how well can a
missile's hit be predicted? If it cannot, a hit-probability head has nothing to learn.

1) collect: fights with trained policies; at every launch keep the shooter's observation (the one it decided on), then
   label the missile 1 (HIT) or 0 (MISS) when it resolves. Missiles still flying when their fight ends (the target was
   already hit by another missile, or time ran out) get no label and are dropped (counted).
2) fit: a small MLP (binary cross-entropy, as the paper's fire head) and baselines; test split by fight. Report AUC,
   Brier score, calibration by decile, and hit rate when launching only above a threshold.

usage: python hit_predict.py --out results/hit_predict/run1 [--fights 3000] [--pilot bvr_attack_bt/40]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from envs.bvr_env import BVREnv, MissileModel  # noqa: E402
from crossplay import load_actor  # noqa: E402


def collect(config, overrides, pilot, fights, seed, both_policy, decisions):
    dev = torch.device('cuda:0')
    env = BVREnv(num_envs=fights, config=config, random_seed=seed, device='cuda:0', overrides=overrides)
    env.reset()
    actor, _ = load_actor(pilot, env, dev)
    rows = torch.arange(env.n, device=dev) if both_policy else env.learner
    h = torch.zeros((len(rows), 1, 128), device=dev)
    M = env.M
    nslot = env.n * M
    slot_obs = torch.zeros((nslot, env.observation_space.shape[0]), device=dev)
    slot_fight = torch.full((nslot,), -1, dtype=torch.long, device=dev)       # fight serial number of the launch
    serial = torch.arange(fights, device=dev)                                   # unique id per fight (grows on restart)
    next_serial = [fights]
    prev = env.missiles.status.clone()
    X, Y, F, SH = [], [], [], []
    dropped = [0]
    is_policy_row = torch.zeros(env.n, dtype=torch.bool, device=dev)
    is_policy_row[rows] = True

    def scan(st):
        nonlocal prev
        done_ = (prev == MissileModel.LAUNCHED) & ((st == MissileModel.HIT) | (st == MissileModel.MISS))
        if done_.any():
            k = done_.nonzero().squeeze(-1)
            X.append(slot_obs[k].cpu()); Y.append((st[k] == MissileModel.HIT).float().cpu())
            F.append(slot_fight[k].cpu()); SH.append(is_policy_row[env.slot_owner[k]].cpu())
        prev = st.clone()

    orig_reset = env._reset

    def _reset(mask):
        if mask.any():
            scan(env.missiles.status)
            slots = mask.repeat_interleave(2).repeat_interleave(M)
            dropped[0] += int((slots & (env.missiles.status == MissileModel.LAUNCHED)).sum())
            k = int(mask.sum())
            serial[mask] = torch.arange(next_serial[0], next_serial[0] + k, device=dev)
            next_serial[0] += k
        orig_reset(mask)
        prev[mask.repeat_interleave(2).repeat_interleave(M)] = MissileModel.INACTIVE
    env._reset = _reset

    for t in range(decisions):
        obs = env._obs()
        with torch.no_grad():
            a, _, h = actor(obs[rows], h, torch.ones((len(rows), 1), device=dev), deterministic=True)
        before = env.missiles.status.clone()
        env.step(a.long())
        st = env.missiles.status
        # launches of this step: INACTIVE -> anything else, unless the fight restarted (then INACTIVE again)
        new = (before == MissileModel.INACTIVE) & (st != MissileModel.INACTIVE)
        # a launch in a fight that ended on the same step is caught by scan() inside _reset only if labelled there;
        # those slots were reset to INACTIVE, so they are simply not seen here (rare)
        if new.any():
            k = new.nonzero().squeeze(-1)
            slot_obs[k] = obs[env.slot_owner[k]]
            slot_fight[k] = serial[env.slot_owner[k] // 2]
            prev[k] = MissileModel.LAUNCHED
        scan(st)
    return (torch.cat(X).numpy(), torch.cat(Y).numpy(), torch.cat(F).numpy(), torch.cat(SH).numpy(), dropped[0])


def auc(score, y):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    # ties: average ranks
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    npos, nneg = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg) if npos and nneg else float('nan')


def fit_mlp(Xtr, ytr, Xte, hidden=64, epochs=300, seed=0):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.ReLU(), torch.nn.Linear(hidden, 1)) if hidden else torch.nn.Linear(xt.shape[1], 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 512):
            b = perm[i:i + 512]
            opt.zero_grad(); lossf(net(xt[b]).squeeze(-1), yt[b]).backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor((Xte - mu) / sd, dtype=torch.float32)).squeeze(-1)).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--fights', type=int, default=3000)
    p.add_argument('--pilot', default='bvr_attack_bt/40')
    p.add_argument('--seed', type=int, default=21)
    p.add_argument('--decisions', type=int, default=600, help='decisions per env (fights restart, max_time 300)')
    args = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    data = {}
    # A: policy (red) vs the behaviour tree (blue); both sides' launches are kept, tagged by shooter
    data['vs_tree'] = collect('bvr_attack_bt', {}, args.pilot, args.fights, args.seed, both_policy=False, decisions=args.decisions)
    # B: the policy flies both aircraft, 4 v 4 (the trained-vs-trained case of WORKLOG section 16/18)
    data['mirror'] = collect('bvr_attack_bt', {'opponent': 'self', 'missiles': [4, 4]}, args.pilot, args.fights, args.seed + 1, both_policy=True, decisions=args.decisions)
    lines = [f'pilot {args.pilot}, {args.fights} envs per setting, {args.decisions} decisions each']
    for key, (X, Y, F, SH, dropped) in data.items():
        np.savez(f'{args.out}_{key}.npz', X=X, Y=Y, F=F, SH=SH)
        test = (F % 2) == 1                                     # split by fight
        lines += ['', f'== {key}: {len(Y)} labelled launches ({dropped} unresolved, dropped), hit rate {Y.mean():.3f}, '
                  f'policy-fired {SH.mean():.3f}']
        for who, m in (('policy shots', SH), ('tree shots', ~SH)):
            if m.sum() < 50:
                continue
            tr, te = m & ~test, m & test
            if Y[tr].sum() < 5 or Y[te].sum() < 5:
                lines.append(f'  {who}: too few hits ({int(Y[m].sum())})'); continue
            p_mlp = fit_mlp(X[tr], Y[tr], X[te])
            p_lin = fit_mlp(X[tr], Y[tr], X[te], hidden=0)
            yte = Y[te]
            base = yte.mean()
            lines.append(f'  {who}: train {tr.sum()} / test {te.sum()}, test hit rate {base:.3f}')
            lines.append(f'    AUC: MLP {auc(p_mlp, yte):.3f} | logistic {auc(p_lin, yte):.3f} | range only (closer = higher) {auc(-X[te, 15], yte):.3f}')
            brier = lambda q: np.mean((q - yte) ** 2)
            lines.append(f'    Brier: MLP {brier(p_mlp):.4f} | logistic {brier(p_lin):.4f} | constant {brier(np.full_like(yte, Y[tr].mean())):.4f}')
            q = np.quantile(p_mlp, np.linspace(0, 1, 11))
            cal = []
            for i in range(10):
                b = (p_mlp >= q[i]) & (p_mlp <= q[i + 1])
                if b.any():
                    cal.append(f'{p_mlp[b].mean():.2f}->{yte[b].mean():.2f}')
            lines.append('    calibration by decile (predicted->actual): ' + ' '.join(cal))
            for thr in (0.3, 0.5, 0.7):
                b = p_mlp >= thr
                if b.any():
                    lines.append(f'    launch only if p >= {thr}: keeps {b.mean():.2f} of shots, hit rate {yte[b].mean():.3f}, '
                                 f'keeps {yte[b].sum() / max(yte.sum(), 1):.2f} of the hits')
    txt = '\n'.join(lines)
    print(txt)
    open(args.out + '.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
