"""
CUDA Graph for LAGF16.step() (2026-12-10, renders/lag_transfer/overnight_1210/WORKLOG.md).

LAGF16.step() launches thousands of small kernels from Python (propagation, atmosphere, the f16.xml flight-control
components one by one, aerodynamics, engine). At any batch size the time is spent launching them, not computing. A CUDA
Graph records the whole step once and replays it with one launch.

The step is written functionally: it reads state tensors from attributes, the property bus and the FCS components, and
assigns new tensors back. A graph replays fixed memory addresses, so:
  * before capture every state tensor is moved into a static buffer, which the graph reads;
  * after each replay the step's outputs (fixed addresses in the graph's memory pool) are copied back into those
    buffers, and the attributes point at the buffers again, so everything outside the step sees ordinary tensors;
  * a tensor replaced from outside between steps (commands written to the bus, a partial reset) is copied into its
    buffer before the replay.
The arithmetic is the recorded eager arithmetic, so the results are bit-for-bit those of the eager step
(check: renders/lag_transfer/overnight_1210/scripts/check_graph.py).

The graph is captured on the third call (two eager steps first, so every lazily created state exists) and captured
again if the set of bus properties changes. Use it through LAGF16Model(..., cuda_graph=True) or config key
`cuda_graph: true`.
"""
import sys

import torch


def _paths(sim):
    """Every per-aircraft state tensor of sim as a path that is looked up afresh each time (the step and reset() replace
    whole dicts and tuples, so holding on to the container objects would go stale)."""
    out = []
    for cont, key, _, _ in sim._per_aircraft():
        if isinstance(cont, tuple):
            out.append(('tuple', cont[1], cont[2]))
        elif cont is sim.bus:
            out.append(('bus', key))
        elif isinstance(cont, dict):
            name = next(k for k, v in vars(sim).items() if v is cont)
            out.append(('dict', name, key))
        elif cont is sim:
            out.append(('attr', key))
        else:                                                   # an FCS component
            loc = next((ci, cj) for ci, (_, comps) in enumerate(sim.channels) for cj, c in enumerate(comps) if c is cont)
            out.append(('comp', loc[0], loc[1], key))
    return list(dict.fromkeys(out))


def _get(sim, path):
    kind = path[0]
    if kind == 'attr':
        return getattr(sim, path[1])
    if kind == 'tuple':
        return getattr(sim, path[1])[path[2]]
    if kind == 'bus':
        return dict.get(sim.bus, path[1])
    if kind == 'dict':
        return dict.get(getattr(sim, path[1]), path[2])
    return getattr(sim.channels[path[1]][1][path[2]], path[3], None)


def _set(sim, path, value):
    kind = path[0]
    if kind == 'attr':
        setattr(sim, path[1], value)
    elif kind == 'tuple':
        tup = list(getattr(sim, path[1]))
        tup[path[2]] = value
        setattr(sim, path[1], tuple(tup))
    elif kind == 'bus':
        dict.__setitem__(sim.bus, path[1], value)
    elif kind == 'dict':
        dict.__setitem__(getattr(sim, path[1]), path[2], value)
    else:
        setattr(sim.channels[path[1]][1][path[2]], path[3], value)


class GraphStep:
    def __init__(self, sim, eager_calls=2):
        if torch.device(sim.device).type != 'cuda':
            raise ValueError('GraphStep needs the sim on a CUDA device')
        self.sim = sim
        self.eager_left = eager_calls
        self.graph = None
        self.captures = 0

    def _capture(self):
        sim = self.sim
        torch.cuda.synchronize()
        # 1. static input buffers, installed in place of the current state tensors
        self.slots = []                     # (path, buf)
        before = _paths(sim)
        for path in before:
            buf = _get(sim, path).clone()
            _set(sim, path, buf)
            self.slots.append((path, buf))
        self.bus_keys = frozenset(sim.bus.keys())
        # 2. record one step; nothing runs, the attributes end up pointing at the graph's output tensors
        g = torch.cuda.CUDAGraph()
        L = sys.modules[type(sim).__module__]           # lag_f16 as the sim's own import named it
        L.GRAPH_SAFE[0] = True
        try:
            with torch.cuda.graph(g):
                sim.step()
                # state the step passes through unchanged (a component's prev = its old state, say) is still a buffer
                # here; copying it back after replay could read a buffer the same copy has already overwritten, so
                # the graph copies it out first
                bufs = {buf.untyped_storage().data_ptr() for _, buf in self.slots}
                for path in _paths(sim):
                    v = _get(sim, path)
                    if v is not None and v.untyped_storage().data_ptr() in bufs:
                        _set(sim, path, v.clone())
        finally:
            L.GRAPH_SAFE[0] = False
        # 3. pair every buffer with the tensor the step leaves in its place; state that is only an output stays there
        self.pairs_in, self.pairs_out = [], []
        for path, buf in self.slots:
            out = _get(sim, path)
            if out is not buf:
                self.pairs_in.append(buf)
                self.pairs_out.append(out)
        known = set(before)
        self.extra = [(path, _get(sim, path)) for path in _paths(sim) if path not in known]
        if frozenset(sim.bus.keys()) != self.bus_keys:
            raise RuntimeError('lag_f16 graph: the step added bus properties during capture')
        # 4. back to the buffers (they still hold the state: capturing ran nothing)
        for path, buf in self.slots:
            _set(sim, path, buf)
        for path, out in self.extra:
            _set(sim, path, out)
        self.graph = g
        self.captures += 1

    def __call__(self):
        sim = self.sim
        if self.eager_left > 0:
            self.eager_left -= 1
            sim.step()
            return
        if self.graph is None or frozenset(sim.bus.keys()) != self.bus_keys:
            self.graph = None
            self._capture()
        # copy in whatever was replaced since the last step (commands, resets)
        for path, buf in self.slots:
            cur = _get(sim, path)
            if cur is not buf:
                if cur is None or cur.shape != buf.shape or cur.dtype != buf.dtype:
                    raise RuntimeError(f'lag_f16 graph: state {path} changed shape or type; cannot replay')
                buf.copy_(cur)
                _set(sim, path, buf)
        self.graph.replay()
        if self.pairs_in:
            torch._foreach_copy_(self.pairs_in, self.pairs_out)
        for path, out in self.extra:
            _set(sim, path, out)
