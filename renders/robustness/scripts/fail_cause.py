import sys, collections
sys.path.insert(0, '/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/renders/robustness/scripts')
import robust_sweep as R
import envs.tasks.control_task as CT
counts = collections.Counter()
for name in ['Overload', 'LowAltitude', 'HighSpeed', 'LowSpeed', 'ExtremeState', 'UnreachPosture', 'Timeout']:
    cls = getattr(CT, name, None)
    if cls is None: continue
    orig = cls.get_termination
    def wrap(self, task, env, info={}, _o=orig, _n=name):
        b, d, e, info = _o(self, task, env, info)
        counts[_n] += int(b.sum())
        return b, d, e, info
    cls.get_termination = wrap
for kind, lv in [(None, None), ('mass', 0.8), ('cg', 0.36), ('act_delay', 200)]:
    counts.clear()
    r = R.evaluate('final/100', kind, lv, tag=f'{kind}={lv}')
    print(f'{kind}={lv}: success {r["success"]*100:.1f}%, failure causes (sim-step hits, may overlap):', dict(counts), flush=True)
