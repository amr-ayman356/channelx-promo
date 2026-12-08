"""Mix a 13 s bed with the promo sound design. Same SFX on every version."""
import sys, numpy as np
from scipy.io import wavfile
import scipy.signal as sg

SR = 48000; FPS = 60; N = 780; DUR = 13.0
bed_path, out_path = sys.argv[1], sys.argv[2]
sr, b = wavfile.read(bed_path); b = b.astype(np.float64)
if b.ndim == 1: b = np.stack([b, b], 1)
b /= max(1e-9, np.max(np.abs(b)))
n = int(DUR * SR)
bed = b[:n].copy()
if len(bed) < n: bed = np.vstack([bed, np.zeros((n - len(bed), 2))])
bed *= 10 ** (-4 / 20)

def whoosh(dur=0.22, f_dark=500, f_bright=2800, peak=0.2, pan=0.0, seed=7):
    m = int(dur * SR); t = np.arange(m) / SR
    noise = np.random.RandomState(seed).randn(m)
    dark = sg.sosfilt(sg.butter(2, f_dark, 'lp', fs=SR, output='sos'), noise)
    bright = sg.sosfilt(sg.butter(2, f_bright, 'lp', fs=SR, output='sos'), noise)
    bright = sg.sosfilt(sg.butter(2, 220, 'hp', fs=SR, output='sos'), bright)
    w = np.linspace(0, 1, m) ** 1.5
    x = (dark * (1 - w) + bright * w)
    x *= np.minimum(t / 0.018, 1.0) * np.exp(-np.maximum(t - 0.018, 0) / (dur * 0.42))
    x /= max(1e-9, np.max(np.abs(x))); x *= peak
    l = np.cos((pan + 1) * np.pi / 4); r = np.sin((pan + 1) * np.pi / 4)
    return np.stack([x * l * 1.414, x * r * 1.414], 1)

def low_hit(dur=1.0, f0=57, peak=0.4):
    m = int(dur * SR); t = np.arange(m) / SR
    f = f0 * (1 + 0.55 * np.exp(-t / 0.045))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t / 0.22) + 0.35 * np.sin(2 * ph) * np.exp(-t / 0.10)
    click = sg.sosfilt(sg.butter(2, 1800, 'lp', fs=SR, output='sos'),
                       np.random.RandomState(11).randn(m)) * np.exp(-t / 0.008) * 0.5
    x = (x + click) * np.minimum(t / 0.004, 1.0)
    x /= max(1e-9, np.max(np.abs(x))); x *= peak
    return np.stack([x, x], 1)

sfx = np.zeros((n, 2))
def add(x, t, gain=1.0):
    i = max(0, int(round(t * SR))); m = min(len(x), n - i)
    if m > 0: sfx[i:i + m] += x[:m] * gain

for k, fr in enumerate(range(42, 58, 2)):                      # eight card arrivals
    add(whoosh(dur=0.10, f_dark=700, f_bright=3200, peak=0.09 + 0.11 * k / 7.0,
               pan=-0.5 + k / 7.0, seed=20 + k), fr / FPS)
add(whoosh(dur=0.30, f_dark=380, f_bright=3000, peak=0.30, seed=3), 186 / FPS)   # merge
add(whoosh(dur=0.34, f_dark=300, f_bright=2400, peak=0.26, seed=4), 486 / FPS)   # screen arrives
add(low_hit(dur=1.0, f0=57, peak=0.40), 748 / FPS)                               # logo

mix = bed + sfx
pk = np.max(np.abs(mix)); ceil = 10 ** (-1 / 20)
if pk != ceil: mix *= ceil / pk
wavfile.write(out_path, SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))
print(f"{out_path}: bed peak {np.max(np.abs(bed)):.3f} sfx peak {np.max(np.abs(sfx)):.3f} "
      f"mix peak {np.max(np.abs(mix)):.3f} ({20*np.log10(np.max(np.abs(mix))):.2f} dBFS) {len(mix)/SR:.3f}s")
