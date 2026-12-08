"""Bed B: original 13 s cue, warm and unhurried. Accordion lead with a light
Egyptian (hijaz) colour over soft low piano chords. Everything synthesised:
reed = detuned harmonic stack with bellows tremolo and valve click,
piano = inharmonic partial stack with hammer noise. Synthetic stereo room."""
import numpy as np, math
from scipy.io import wavfile
import scipy.signal as sg

SR = 48000; DUR = 13.0; N = int(DUR * SR)
BAR = 3.25; BEAT = BAR / 4.0
rng = np.random.RandomState(20261208)
def mtof(m): return 440.0 * 2 ** ((m - 69) / 12.0)

def accordion(midi, dur, vel):
    f0 = mtof(midi); n = int(dur * SR); t = np.arange(n) / SR
    # bellows tremolo and a reed that settles a few cents into pitch
    trem = 1 + 0.06 * np.sin(2 * math.pi * 5.4 * t + rng.uniform(0, 6.3))
    bend = 2 ** ((-7.0 * np.exp(-t / 0.06)) / 1200.0)
    vib = 2 ** ((5.5 * np.sin(2 * math.pi * 5.1 * t + rng.uniform(0, 6.3))) / 1200.0)
    out = np.zeros(n)
    for det in (-6.5, 0.0, 6.5):                    # musette: three reeds per note
        fd = f0 * 2 ** (det / 1200.0)
        for k in range(1, 11):
            f = fd * k * vib * bend
            if f0 * k > 4000: break
            out += (1.0 / k ** 1.45) * np.sin(2 * math.pi * f * t + rng.uniform(0, 6.3))
    env = (1 - np.exp(-t / 0.05)) * np.minimum(1.0, ((dur - t) / 0.13).clip(0, 1))
    out *= env * trem
    # valve click and a breath of air at the start
    cn = int(0.02 * SR)
    click = rng.randn(cn) * np.exp(-np.arange(cn) / (0.004 * SR))
    click = sg.sosfilt(sg.butter(2, 3200, 'lp', fs=SR, output='sos'), click)
    out[:cn] += click / max(1e-9, np.max(np.abs(click))) * 0.12 * vel
    out = sg.sosfilt(sg.butter(2, 4000, 'lp', fs=SR, output='sos'), out)
    out = sg.sosfilt(sg.butter(2, 200, 'hp', fs=SR, output='sos'), out)
    return out * vel * 0.13

def piano(midi, dur, vel):
    f0 = mtof(midi); n = int(dur * SR); t = np.arange(n) / SR
    B = 0.00018 * (2 ** ((midi - 60) / 24.0))
    tau1 = 3.4 * (2 ** (-(midi - 60) / 30.0))
    out = np.zeros(n); k = 1
    while True:
        fk = k * f0 * math.sqrt(1 + B * k * k)
        if fk > 5200 or k > 14: break
        comb = 0.55 + 0.45 * abs(math.sin(math.pi * k * 0.117))
        amp = comb / (k ** 1.9)
        tau = tau1 / (1 + 1.2 * (k - 1))
        env = (np.exp(-t / tau) + 0.28 * np.exp(-t / 0.09)) * (1 - np.exp(-t / 0.004))
        for cents in (-0.25, 0.25):
            f = fk * 2 ** (cents / 1200.0)
            out += (amp / 2) * env * np.sin(2 * math.pi * f * t + rng.uniform(0, 6.3))
        k += 1
    hn = int(0.028 * SR)
    h = rng.randn(hn) * np.exp(-np.arange(hn) / (0.0035 * SR))
    h = sg.sosfilt(sg.butter(2, 1400 + 2200 * vel, 'lp', fs=SR, output='sos'), h)
    h = sg.sosfilt(sg.butter(2, 260, 'hp', fs=SR, output='sos'), h)
    out[:hn] += h / max(1e-9, np.max(np.abs(h))) * 0.14 * vel
    tn = int(0.05 * SR); tt = np.arange(tn) / SR
    out[:tn] += 0.06 * vel * np.sin(2 * math.pi * f0 * 0.5 * tt) * np.exp(-tt / 0.012)
    out *= vel ** 1.2
    rel = int(0.18 * SR)
    if n > rel + 10: out[-rel:] *= np.linspace(1, 0.2, rel) ** 1.3
    return out

def place(buf, x, t0, gain=1.0, pan=0.0):
    i = max(0, int(round(t0 * SR))); m = min(len(x), len(buf) - i)
    if m <= 0: return
    l = math.cos((pan + 1) * math.pi / 4) * 1.414
    r = math.sin((pan + 1) * math.pi / 4) * 1.414
    buf[i:i + m, 0] += x[:m] * gain * l
    buf[i:i + m, 1] += x[:m] * gain * r

bed = np.zeros((N, 2))
def jit(t, s=0.009): return t + rng.normal(0, s)
def jv(v): return v * (1.0 + rng.normal(0, 0.05))

# --- accordion melody, D minor with hijaz colour (Bb and C# against D)
lead = [(0.0, 69, 1.4, .58), (1.5, 74, 0.9, .62), (2.5, 77, 0.9, .60), (3.5, 76, 1.4, .56),
        (5.0, 74, 1.2, .58), (6.5, 72, 0.7, .50), (7.25, 70, 0.9, .54),
        (8.25, 67, 1.2, .56), (9.5, 69, 1.0, .58), (10.5, 70, 0.6, .54), (11.1, 73, 1.3, .64),
        (12.6, 74, 2.2, .68)]
for b, m, d, v in lead:
    place(bed, accordion(m, max(0.30, d * BEAT - 0.10), jv(v)), jit(b * BEAT), 1.0, pan=-0.08)

# --- low piano chords, one per bar, slow and soft
chords = [(0.0, [38, 45, 50, 53], 0.34), (4.0, [34, 41, 46, 50], 0.34),
          (8.0, [31, 38, 43, 46], 0.36), (12.0, [33, 45, 50, 52], 0.38),
          (13.0, [26, 38, 45, 50, 53], 0.42)]
for b, notes, v in chords:
    for i, m in enumerate(notes):
        dur = (13.0 - b * BEAT) if b >= 12 else 2.7
        place(bed, piano(m, dur, jv(v) * (1.0 - 0.05 * i)), jit(b * BEAT + i * 0.04), 1.0, pan=0.2)

# --- room
def room_ir(seed, length=1.8, rt=0.45):
    r = np.random.RandomState(seed); n = int(length * SR); t = np.arange(n) / SR
    ir = r.randn(n) * np.exp(-t / rt)
    ir = sg.sosfilt(sg.butter(2, 6000, 'lp', fs=SR, output='sos'), ir)
    ir = sg.sosfilt(sg.butter(2, 170, 'hp', fs=SR, output='sos'), ir)
    for d, g in [(0.011, .5), (0.019, .38), (0.027, .3), (0.041, .22), (0.058, .16)]:
        i = int(d * SR)
        if i < n: ir[i] += g
    return ir / np.max(np.abs(ir))
for ch, seed in ((0, 1), (1, 2)):
    bed[:, ch] = bed[:, ch] * 0.86 + sg.fftconvolve(bed[:, ch], room_ir(seed))[:N] * 0.24

t = np.arange(N) / SR
bed *= (0.90 + 0.10 * np.clip((t - 0.5) / 9.0, 0, 1))[:, None]
tail = int(0.5 * SR)
bed[-tail:] *= (0.5 * (1 + np.cos(np.pi * np.linspace(0, 1, tail))))[:, None]
bed[:int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
bed *= 10 ** (-4 / 20) / max(1e-9, np.max(np.abs(bed)))
wavfile.write('/downloads/bedB.wav', SR, (np.clip(bed, -1, 1) * 32767).astype(np.int16))
print("bedB %.3f s peak -4 dBFS" % (N / SR))
for s in range(13):
    i = int(s * SR); j = int((s + 1) * SR)
    print("  %2ds %6.1f dBFS" % (s, 20 * np.log10(max(1e-9, np.sqrt(np.mean(bed[i:j] ** 2))))))
