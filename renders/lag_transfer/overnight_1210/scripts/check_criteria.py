"""
Success criteria for the "keep going until it works" rounds (2026-12-11, WORKLOG section 25). One checkpoint passes when
  S1  vs the behaviour tree (eval_attack.py bvr_attack_bt, 1000 fights): red wins >= 0.97
  S2  cross-play net (P(win) - P(loss)) vs bvr_dodge_robust/19 (the pure evader the league alone could not kill) >= +0.50
  S3  net >= 0.00 vs each previous best: bvr_attack_bt/49, bvr_league/49, bvr_league_slfire/49
  S4  net >= +0.80 vs bt, rule, bvr_selfplay_robust/99
usage: python check_criteria.py <exp>/<ep> [suffix, e.g. _t0.3 = judged at fire threshold 0.3]   (reads logs/eval_bvr_attack_bt_<exp>-<ep>.log, results/crossplay/round_<exp>_ep<ep>.txt)
"""
import re
import sys

spec = sys.argv[1]
suf = sys.argv[2] if len(sys.argv) > 2 else ''
exp, ep = spec.split('/')
ev = open(f'logs/eval_bvr_attack_bt_{exp}-{ep}{suf}.log').read()
s1 = float(re.search(r'all\s*:.*?red wins \(blue lost, red alive\) ([0-9.]+)', ev).group(1))
txt = open(f'results/crossplay/round_{exp}_ep{ep}{suf}.txt').read().split('DRAW share')[0]
lines = [l for l in txt.splitlines() if re.match(r'^\S+\s+[.+-]', l)]
names = [l.split()[0] for l in lines]
row = lines[0].split()[1:1 + len(names)]
net = {n: float(v) for n, v in zip(names, row) if v != '.'}
short = {'dodgeR/19': 'dodgeR/19', 'attack_bt/49': 'attack_bt/49', 'league/49': 'league/49',
         'league_slfire/49': 'league_slfire/49', 'selfplayR/99': 'selfplayR/99', 'bt': 'bt', 'rule': 'rule'}
def g(k):
    for n in net:
        if n == k or n.endswith(k):
            return net[n]
    raise KeyError(k)
res = [('S1 vs tree win >= 0.97', s1, s1 >= 0.97),
       ('S2 net vs dodgeR/19 >= +0.50', g('dodgeR/19'), g('dodgeR/19') >= 0.5)]
for k in ('attack_bt/49', 'league/49', 'league_slfire/49'):
    res.append((f'S3 net vs {k} >= 0', g(k), g(k) >= 0.0))
for k in ('bt', 'rule', 'selfplayR/99'):
    res.append((f'S4 net vs {k} >= +0.80', g(k), g(k) >= 0.8))
ok = all(r[2] for r in res)
print(f'{spec}{suf}: {"PASS" if ok else "FAIL"} ({sum(r[2] for r in res)}/{len(res)})')
for name, v, p in res:
    print(f'  {"ok  " if p else "FAIL"} {name:32s} {v:+.3f}')
