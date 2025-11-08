import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# --- funciones auxiliares ---
def sinc(x):
    return np.sinc(x)

def fir_lowpass(fc, N, fs, window=np.hamming):
    M = (N - 1) // 2
    n = np.arange(-M, M + 1)
    h_ideal = 2 * fc / fs * sinc(2 * fc * n / fs)
    w = window(N)
    h = h_ideal * w
    return h / np.sum(h)

def fir_highpass(fc, N, fs, window=np.hamming):
    h_lp = fir_lowpass(fc, N, fs, window)
    N = len(h_lp)
    M = (N - 1) // 2
    delta = np.zeros(N)
    delta[M] = 1.0
    return delta - h_lp

def fir_bandpass(f1, f2, N, fs, window=np.hamming):
    h_lp2 = fir_lowpass(f2, N, fs, window)
    h_lp1 = fir_lowpass(f1, N, fs, window)
    return h_lp2 - h_lp1

def freq_response(h, fs, nfft=4096):
    H = np.fft.rfft(h, n=nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    H_db = 20 * np.log10(np.abs(H) + 1e-12)
    return f, H_db

# --- parámetros base ---
fs = 1000.0
N = 101
fc_lp = 120.0
fc_hp = 150.0
f1_bp = 80.0
f2_bp = 220.0

# --- creación de figura ---
fig, ax = plt.subplots(figsize=(9, 6))
plt.subplots_adjust(bottom=0.35)

# líneas iniciales
f, Hlp = freq_response(fir_lowpass(fc_lp, N, fs), fs)
_, Hhp = freq_response(fir_highpass(fc_hp, N, fs), fs)
_, Hbp = freq_response(fir_bandpass(f1_bp, f2_bp, N, fs), fs)

line_lp, = ax.plot(f, Hlp, label=" Pasa Bajos")
line_hp, = ax.plot(f, Hhp, label=" Pasa Altos")
line_bp, = ax.plot(f, Hbp, label=" Pasa Bandas")

ax.set_xlabel("Frecuencia (Hz)")
ax.set_ylabel("Magnitud (dB)")
ax.set_title("Filtros FIR Interactivos (Pasa Bajos, Altos y Bandas) ✨")
ax.grid(True)
ax.legend()

# --- sliders ---
axcolor = "lightpink"
ax_lp = plt.axes([0.15, 0.25, 0.65, 0.03], facecolor=axcolor)
ax_hp = plt.axes([0.15, 0.18, 0.65, 0.03], facecolor=axcolor)
ax_f1 = plt.axes([0.15, 0.11, 0.65, 0.03], facecolor=axcolor)
ax_f2 = plt.axes([0.15, 0.04, 0.65, 0.03], facecolor=axcolor)

slider_lp = Slider(ax_lp, "fc LP (Hz)", 10, fs/2-10, valinit=fc_lp)
slider_hp = Slider(ax_hp, "fc HP (Hz)", 10, fs/2-10, valinit=fc_hp)
slider_f1 = Slider(ax_f1, "f1 BP (Hz)", 10, fs/2-20, valinit=f1_bp)
slider_f2 = Slider(ax_f2, "f2 BP (Hz)", 20, fs/2-10, valinit=f2_bp)

# --- función de actualización ---
def update(val):
    fc_lp_ = slider_lp.val
    fc_hp_ = slider_hp.val
    f1_ = slider_f1.val
    f2_ = slider_f2.val

    # Evitar que f1 >= f2
    if f1_ >= f2_:
        return

    f, Hlp = freq_response(fir_lowpass(fc_lp_, N, fs), fs)
    _, Hhp = freq_response(fir_highpass(fc_hp_, N, fs), fs)
    _, Hbp = freq_response(fir_bandpass(f1_, f2_, N, fs), fs)

    line_lp.set_ydata(Hlp)
    line_hp.set_ydata(Hhp)
    line_bp.set_ydata(Hbp)
    fig.canvas.draw_idle()

# --- vincular sliders ---
slider_lp.on_changed(update)
slider_hp.on_changed(update)
slider_f1.on_changed(update)
slider_f2.on_changed(update)

plt.show() 