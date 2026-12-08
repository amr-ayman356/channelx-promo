import numpy as np
from scipy.io import wavfile
import scipy.signal as sg

SR = 48000
FPS = 60
N = 780
DUR = N / FPS   # 13.000

sr, mus = wavfile.read('/downloads/pb48.wav')
mus = mus.astype(np.float64)
if mus.ndim == 1:
    mus = np.stack([mus, mus], 1)
mus /= np.max(np.abs(mus))

START = 69.08
i0 = int(round(START * SR)); n = int(round(DUR * SR))
bed = mus[i0:i0 + n].copy()
if len(bed) < n:
    bed = np.vstack([bed, np.zeros((n - len(bed), 2))])

def fade_curve(n, kind='in'):
    u = np.linspace(0, 1, n)
    return u if kind == 'in' else 0.5 * (1 + np.cos(np.pi * u))

fi = int(0.015 * SR); fo = int(0.5 * SR)
bed[:fi] *= fade_curve(fi, 'in')[:, None]
bed[-fo:] *= fade_curve(fo, 'out')[:, None]

# music sits at -4 dBFS peak
bed *= 10 ** (-4 / 20) / max(1e-9, np.max(np.abs(bed)))

def whoosh(dur=0.22, f_dark=500, f_bright=2800, peak=0.2, pan=0.0, seed=7):
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.RandomState(seed)
    noise = rng.randn(n)
    dark = sg.sosfilt(sg.butter(2, f_dark, 'lp', fs=SR, output='sos'), noise)
    bright = sg.sosfilt(sg.butter(2, f_bright, 'lp', fs=SR, output='sos'), noise)
    bright = sg.sosfilt(sg.butter(2, 220, 'hp', fs=SR, output='sos'), bright)
    w = np.linspace(0, 1, n) ** 1.5
    x = dark * (1 - w) + bright * w
    env = np.minimum(t / 0.018, 1.0) * np.exp(-np.maximum(t - 0.018, 0) / (dur * 0.42))
    x *= env
    x /= max(1e-9, np.max(np.abs(x)))
    x *= peak
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    return np.stack([x * l * 1.414, x * r * 1.414], 1)

def low_hit(dur=1.0, f0=58, peak=0.4):
    n = int(dur * SR); t = np.arange(n) / SR
    f = f0 * (1 + 0.55 * np.exp(-t / 0.045))
    phase = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(phase) * np.exp(-t / 0.22)
    tone += 0.35 * np.sin(2 * phase) * np.exp(-t / 0.10)
    rng = np.random.RandomState(11)
    click = sg.sosfilt(sg.butter(2, 1800, 'lp', fs=SR, output='sos'), rng.randn(n)) * np.exp(-t / 0.008) * 0.5
    x = tone + click
    x *= np.minimum(t / 0.004, 1.0)
    x /= max(1e-9, np.max(np.abs(x)))
    x *= peak
    return np.stack([x, x], 1)

sfx = np.zeros((n, 2))

def add(buf, x, t, gain=1.0):
    i = int(round(t * SR))
    if i >= n: return
    m = min(len(x), n - i)
    buf[i:i + m] += x[:m] * gain

# 1. the eight card arrivals (frames 42,44,...,56)
for k, fr in enumerate(range(42, 58, 2)):
    g = 0.09 + 0.11 * (k / 7.0)
    pan = -0.5 + 1.0 * (k / 7.0)
    add(sfx, whoosh(dur=0.10, f_dark=700, f_bright=3200, peak=g, pan=pan, seed=20 + k), fr / FPS)

# 2. the merge (frames 186-189): the two words melt together
add(sfx, whoosh(dur=0.30, f_dark=380, f_bright=3000, peak=0.30, pan=0.0, seed=3), 186 / FPS)

# 3. the product screen arrives (frame 486)
add(sfx, whoosh(dur=0.34, f_dark=300, f_bright=2400, peak=0.26, pan=0.0, seed=4), 486 / FPS)

# 4. the logo lands (frame 748)
add(sfx, low_hit(dur=1.0, f0=57, peak=0.40), 748 / FPS)

mix = bed + sfx
pk = np.max(np.abs(mix))
print(f"music peak {np.max(np.abs(bed)):.3f}  sfx peak {np.max(np.abs(sfx)):.3f}  mix peak {pk:.3f} ({20*np.log10(pk):.2f} dBFS)")
ceil = 10 ** (-1 / 20)  # -1 dBFS ceiling
if pk != ceil:
    mix *= ceil / pk
    print(f"scaled mix by {ceil/pk:.3f} -> peak {np.max(np.abs(mix)):.3f} ({20*np.log10(np.max(np.abs(mix))):.2f} dBFS)")

wavfile.write('/downloads/mix48.wav', SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))
print("wrote mix48.wav", mix.shape, f"{len(mix)/SR:.3f}s")
