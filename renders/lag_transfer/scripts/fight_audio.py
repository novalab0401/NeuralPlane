"""
Sound track for a fight_video3d.py video, synthesised from the same 60 Hz record (2026-12-12, overnight_1210 WORKLOG §25).

Nothing is a recording: every sound is filtered noise or tones whose loudness/pitch follow the recorded state at the
sim time each video sample shows (the same playback_times() as the video, so slow motion stretches events with it).

    left  (red aircraft, chase camera)
        engine      low rumble + mid roar + turbine whine, loudness and whine pitch follow red's thrust
        afterburner extra low roar above military thrust
        wind        hiss growing with airspeed^2, buffet growing with load factor above 3 g
        RWR         warning beeps while an enemy missile is in flight at red; faster as it closes
    right (missile camera)
        launch      thump + whoosh at each red launch (blue launches: quieter, distant)
        motor       rocket roar while the red missile the camera rides is burning
        hit         explosion (low boom + crackle) when a missile hits; a short swish when it misses

usage:
    python fight_audio.py <rec60 .npz> --fight 26 --video <the mp4 made from it>      # writes <video>_sound.mp4
    (the video must be the non --realtime one; --t0/--t1 as given to fight_video3d.py)
"""
import argparse
import os
import subprocess
import sys
import wave

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fight_video3d as V  # noqa: E402
import imageio_ffmpeg  # noqa: E402

SR = 48000


def band(x, lo, hi, order=2):
    if lo is None:
        sos = signal.butter(order, hi, 'lowpass', fs=SR, output='sos')
    elif hi is None:
        sos = signal.butter(order, lo, 'highpass', fs=SR, output='sos')
    else:
        sos = signal.butter(order, [lo, hi], 'bandpass', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def norm(x):
    return x / (np.abs(x).max() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--fight', type=int, default=0)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--video', required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    F = V.Fight(args.rec, args.fight, args.t0, args.t1)
    taus, _ = V.playback_times(F)
    n = int(len(taus) / V.FPS * SR)
    tv = np.arange(n) / SR                                   # video time of each sample
    tau = np.interp(tv, np.arange(len(taus)) / V.FPS, taus)  # sim time shown at that moment
    ii = np.clip(((tau - F.t[0]) / F.dt).astype(int), 0, F.T - 1)

    def at(x):                                                # per-step series -> per-sample (nearest step)
        return x[ii]

    def vid_time(te):
        return float(np.searchsorted(taus, te)) / V.FPS

    noise = lambda: rng.standard_normal(n)
    L = np.zeros(n)
    R = np.zeros(n)

    # ---------------- red aircraft (left)
    alive = at(F.alive[:, 0].astype(float))
    thr = np.clip(at(F.u[:, 0, 0]) / 17500.0, 0.0, 1.7)
    thr = signal.sosfilt(signal.butter(1, 2.0, 'lowpass', fs=SR, output='sos'), thr)       # spool lag
    vt = at(F.s[:, 0, 6]) / 900.0
    nz = at(F.nz[:, 0])
    rumble = norm(band(noise(), None, 180, 3)) * (0.35 + 0.45 * thr)
    roar = norm(band(noise(), 400, 2200)) * (0.08 + 0.22 * thr)
    f_wh = 1500 + 1700 * np.clip(thr, 0, 1)
    whine = np.sin(2 * np.pi * np.cumsum(f_wh) / SR) * 0.035 * thr + np.sin(2 * np.pi * np.cumsum(2.02 * f_wh) / SR) * 0.012 * thr
    ab = norm(band(noise(), 30, 120, 3)) * 0.5 * np.clip((thr - 1.0) / 0.3, 0, 1)
    wind = norm(band(noise(), 2500, None)) * 0.12 * vt ** 2
    buffet = norm(band(noise(), 15, 60, 3)) * 0.25 * np.clip((nz - 3.0) / 4.0, 0, 1)
    L += (rumble + roar + whine + ab + wind + buffet) * alive

    # RWR: an enemy missile (target red) in flight; beep period 0.7 s far -> 0.07 s close
    d_in = np.full(F.T, np.inf)
    for j in range(F.n_m):
        if F.m_target[j] == 0:
            fl = F.mstat[:, j] == 0
            d = np.linalg.norm(F.mpos[:, j] - F.pos[:, 0], axis=-1)
            d_in = np.where(fl, np.minimum(d_in, d), d_in)
    d_in = at(d_in)
    warn = np.isfinite(d_in) & (alive > 0)
    period = np.clip(0.07 + 0.63 * (np.where(warn, d_in, 1e5) / 15000.0), 0.07, 0.7)
    ph = np.cumsum(1.0 / period) / SR                        # beats in video time
    on = (np.mod(ph, 1.0) < 0.45) & warn
    tone = np.sign(np.sin(2 * np.pi * 1150 * tv)) * 0.5 + np.sin(2 * np.pi * 2300 * tv) * 0.3
    gate = signal.sosfilt(signal.butter(1, 300, 'lowpass', fs=SR, output='sos'), on.astype(float))
    L += tone * gate * 0.09
    R += tone * gate * 0.03

    # ---------------- missiles (right)
    def put(dst, t_v, snd, gain):
        k = int(t_v * SR)
        if k >= n:
            return
        m = min(len(snd), n - k)
        dst[k:k + m] += snd[:m] * gain

    def env(dur, attack, decay):
        t = np.arange(int(dur * SR)) / SR
        return np.minimum(t / attack, 1.0) * np.exp(-t / decay)

    for (te, kind, j, text) in F.events:
        tv0 = vid_time(te)
        red = F.m_owner[j] == 0 if kind != 'lost' else None
        if kind == 'launch':
            e = env(2.5, 0.02, 0.6)
            wh = norm(band(rng.standard_normal(len(e)), 300, 3000)) * e
            th = np.sin(2 * np.pi * 55 * np.arange(len(e)) / SR) * env(2.5, 0.005, 0.12)
            put(R, tv0, wh * 0.6 + th * 0.8, 1.0 if red else 0.35)
            put(L, tv0, wh * 0.4 + th * 0.6, 0.8 if red else 0.25)
        elif kind == 'end':
            if 'HIT' in text:
                e = env(6.0, 0.004, 1.2)
                boom = norm(band(rng.standard_normal(len(e)), None, 220, 3)) * e
                tt = np.arange(len(e)) / SR
                thump = np.sin(2 * np.pi * (70 * np.exp(-tt / 0.3) + 30) * tt) * np.exp(-tt / 0.5)
                crack = norm(band(rng.standard_normal(len(e)), 1500, None)) * env(6.0, 0.002, 0.25) * (rng.random(len(e)) < 0.02)
                ex = boom * 1.0 + thump * 0.9 + crack * 0.6
                put(R, tv0, ex, 1.0 if red else 0.6)
                put(L, tv0, ex, 0.55 if red else 1.0)
            else:
                e = env(1.2, 0.15, 0.25)
                sw = norm(band(rng.standard_normal(len(e)), 800, 5000)) * e
                put(R, tv0, sw, 0.35)

    # rocket motor of red missiles while burning (the missile camera rides them)
    burn = np.zeros(F.T)
    for j in range(F.n_m):
        if F.m_owner[j] == 0:
            burn = np.maximum(burn, ((F.mstat[:, j] == 0) & (F.mt[:, j] <= F.t_thrust)).astype(float))
    burn = signal.sosfilt(signal.butter(1, 4.0, 'lowpass', fs=SR, output='sos'), at(burn))
    motor = norm(band(noise(), 150, 1800)) * 0.35 + norm(band(noise(), None, 90, 3)) * 0.3
    R += motor * burn
    # a quiet bed of wind on the missile side so it is never silent
    R += norm(band(noise(), 1500, None)) * 0.03

    st = np.stack([L, R], -1)
    st = np.tanh(st / (np.percentile(np.abs(st), 99.9) + 1e-9) * 0.9) * 0.9
    fade = np.minimum(1.0, np.minimum(tv / 0.5, (tv[-1] - tv) / 0.8))[:, None]
    pcm = (st * fade * 32767).astype(np.int16)
    wav = args.video.replace('.mp4', '_sound.wav')
    with wave.open(wav, 'wb') as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    out = args.video.replace('.mp4', '_sound.mp4')
    if os.path.exists(out):
        k = 1
        while os.path.exists(out.replace('.mp4', f'_v{k}.mp4')):
            k += 1
        out = out.replace('.mp4', f'_v{k}.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', args.video, '-i', wav, '-map', '0:v',
                    '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-shortest', '-movflags', '+faststart', out],
                   check=True)
    print('saved', out, f'({len(taus) / V.FPS:.1f} s; wav {wav})')


if __name__ == '__main__':
    main()
