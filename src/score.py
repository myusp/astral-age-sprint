"""Original synth score for ASTRAL AGE: 64 s of slow 80s New Age space music.

Everything is synthesised here with numpy: detuned pads, a deep drone, glass
bells, soft toms and a gong at every shot change.  No samples, no borrowed
music.
"""
from __future__ import annotations

import os
import wave

import numpy as np

SR = 44100
DUR = 64.0
N = int(SR * DUR)

rng = np.random.default_rng(1987)


def midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def env_ad(n: int, attack: float, decay: float, curve: float = 1.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    a = np.clip(t / max(1e-3, attack), 0, 1)
    d = np.exp(-np.maximum(0, t - attack) / max(1e-3, decay)) ** curve
    return a * d


def pad_note(freq: float, n: int, attack: float, release: float,
             detune: float = 0.0, bright: float = 0.5) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    f = freq * (1.0 + detune)
    sig = np.sin(2 * np.pi * f * t)
    sig += bright * 0.45 * np.sin(2 * np.pi * f * 2.001 * t + 0.3)
    sig += bright * 0.22 * np.sin(2 * np.pi * f * 3.002 * t + 1.1)
    sig += bright * 0.10 * np.sin(2 * np.pi * f * 4.997 * t + 2.0)
    # slow chorus
    sig *= 0.9 + 0.1 * np.sin(2 * np.pi * 0.13 * t + rng.uniform(0, 6.28))
    e = np.minimum(1.0, t / max(0.01, attack)) * np.minimum(
        1.0, np.maximum(0.0, (n / SR - t) / max(0.01, release)))
    return (sig * e).astype(np.float32)


def add(buf: np.ndarray, sig: np.ndarray, at: float, gain: float = 1.0,
        pan: float = 0.0):
    i = int(at * SR)
    if i >= buf.shape[1]:
        return
    j = min(buf.shape[1], i + len(sig))
    seg = sig[: j - i] * gain
    l = np.sqrt(0.5 * (1.0 - pan))
    r = np.sqrt(0.5 * (1.0 + pan))
    buf[0, i:j] += seg * l
    buf[1, i:j] += seg * r


def delay_network(buf: np.ndarray, taps=((0.117, 0.42), (0.191, 0.30),
                                         (0.277, 0.22), (0.379, 0.15),
                                         (0.523, 0.10))) -> np.ndarray:
    out = buf.copy()
    for dt, g in taps:
        d = int(dt * SR)
        out[:, d:] += buf[:, :-d] * g
        out[0, d:] += buf[1, :-d] * g * 0.35
        out[1, d:] += buf[0, :-d] * g * 0.35
    return out


def soft_limit(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive)


def main() -> None:
    pad = np.zeros((2, N), dtype=np.float32)
    bass = np.zeros((2, N), dtype=np.float32)
    arp = np.zeros((2, N), dtype=np.float32)
    perc = np.zeros((2, N), dtype=np.float32)

    # 16 chords, four seconds each
    chords = [
        (50, [50, 57, 62, 65]),   # Dm
        (46, [46, 53, 58, 62]),   # Bbmaj7
        (41, [41, 48, 53, 57]),   # F
        (48, [48, 55, 60, 64]),   # C
        (50, [50, 57, 62, 65]),   # Dm
        (43, [43, 50, 55, 58]),   # Gm
        (46, [46, 53, 58, 62]),   # Bb
        (45, [45, 52, 57, 61]),   # A
        (50, [50, 57, 62, 65]),
        (46, [46, 53, 58, 62]),
        (41, [41, 48, 53, 57]),
        (48, [48, 55, 60, 64]),
        (43, [43, 50, 55, 58]),
        (46, [46, 53, 58, 62]),
        (45, [45, 52, 57, 61]),
        (50, [50, 57, 62, 65, 69]),
    ]
    for k, (root, notes) in enumerate(chords):
        t0 = k * 4.0
        for j, m in enumerate(notes):
            f = midi(m)
            pan = -0.45 + 0.30 * (j / max(1, len(notes) - 1))
            add(pad, pad_note(f, int(4.8 * SR), 1.3, 1.1, detune=-0.0018,
                              bright=0.55), t0, 0.16, pan)
            add(pad, pad_note(f * 1.005, int(4.8 * SR), 1.6, 1.0,
                              detune=0.0016, bright=0.40), t0, 0.13, -pan)
        # bass root and fifth
        add(bass, pad_note(midi(root - 12), int(4.4 * SR), 0.35, 1.4,
                           bright=0.25), t0, 0.24, 0.0)
        add(bass, pad_note(midi(root - 5), int(4.4 * SR), 0.5, 1.3,
                           bright=0.12), t0, 0.10, 0.0)

    # glass-bell arpeggio, one note every half second
    scale = [62, 65, 69, 72, 74, 77, 81, 84]
    for i in range(int(DUR / 0.5)):
        t0 = i * 0.5
        m = scale[(i * 3 + (i // 8)) % len(scale)]
        f = midi(m)
        n = int(3.2 * SR)
        tt = np.arange(n, dtype=np.float32) / SR
        bell = (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2.2)
                + 0.35 * np.sin(2 * np.pi * f * 2.01 * tt) * np.exp(-tt * 3.6)
                + 0.18 * np.sin(2 * np.pi * f * 3.99 * tt) * np.exp(-tt * 5.0))
        bell *= np.minimum(1.0, tt / 0.006)
        pan = 0.55 * np.sin(i * 0.9)
        gain = 0.075 * (0.6 + 0.4 * np.sin(i * 0.37) ** 2)
        add(arp, bell.astype(np.float32), t0, gain, pan)

    # deep drone
    t = np.arange(N, dtype=np.float32) / SR
    drone = (0.55 * np.sin(2 * np.pi * midi(38) * t)
             + 0.30 * np.sin(2 * np.pi * midi(45) * t + 0.7)
             + 0.18 * np.sin(2 * np.pi * midi(50) * t + 1.9))
    drone *= 0.75 + 0.25 * np.sin(2 * np.pi * 0.035 * t)
    pad[0] += drone * 0.10
    pad[1] += drone * 0.10

    # soft heartbeat and air
    for b in range(16):
        t0 = b * 4.0
        n = int(1.2 * SR)
        tt = np.arange(n, dtype=np.float32) / SR
        kick = np.sin(2 * np.pi * (52 - 22 * np.minimum(1, tt * 8)) * tt) * np.exp(-tt * 5.5)
        add(perc, kick.astype(np.float32), t0, 0.22, 0.0)
        add(perc, kick.astype(np.float32), t0 + 2.0, 0.10, 0.0)

    # airy shaker on eighths
    for i in range(int(DUR / 0.5)):
        n = int(0.10 * SR)
        noise = rng.normal(0, 1, n).astype(np.float32)
        noise = np.diff(noise, prepend=0.0)
        e = np.exp(-np.arange(n) / (0.025 * SR))
        add(perc, (noise * e * 0.05).astype(np.float32), i * 0.5,
            0.10 * (0.5 + 0.5 * (i % 4 == 0)), 0.35 * np.sin(i * 1.7))

    # gong + riser at every shot boundary
    for b in range(1, 8):
        t0 = b * 8.0
        n = int(4.0 * SR)
        tt = np.arange(n, dtype=np.float32) / SR
        f0 = midi(38) * (1.0 + 0.02 * (b % 2))
        gong = sum(a * np.sin(2 * np.pi * f0 * r * tt + r) * np.exp(-tt * d)
                   for a, r, d in ((0.5, 1.0, 0.9), (0.3, 1.47, 1.4),
                                   (0.2, 2.09, 2.0), (0.12, 2.71, 2.6),
                                   (0.08, 3.93, 3.2)))
        gong *= np.minimum(1.0, tt / 0.004)
        add(perc, gong.astype(np.float32), t0, 0.16, 0.0)
        # reverse-noise swell
        rn = int(1.1 * SR)
        sweep = rng.normal(0, 1, rn).astype(np.float32)
        sweep = np.diff(sweep, prepend=0.0)
        sweep *= np.linspace(0, 1, rn, dtype=np.float32) ** 2
        add(perc, sweep * 0.10, t0 - 1.1, 0.9, 0.0)

    # open the film
    add(pad, pad_note(midi(74), int(6.0 * SR), 0.05, 0.35, bright=0.2),
        0.15, 0.05, -0.2)
    add(pad, pad_note(midi(81), int(5.0 * SR), 0.05, 0.30, bright=0.2),
        0.4, 0.04, 0.3)

    mix = pad + bass + arp * 1.3 + perc
    mix = delay_network(mix)
    mix = soft_limit(mix, 1.2)
    peak = float(np.max(np.abs(mix)))
    mix = mix / max(1e-9, peak) * 0.88

    # global fade in/out
    fade = int(1.5 * SR)
    mix[:, :fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    out = int(3.5 * SR)
    mix[:, -out:] *= np.linspace(1, 0, out, dtype=np.float32)

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "score.wav")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pcm = (np.clip(mix.T, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(path, pcm.shape, "peak", peak)


if __name__ == "__main__":
    main()
