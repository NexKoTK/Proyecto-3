# ===============================================================
# ACTIVIDAD: 3
# Asignatura: Señales y Sistemas
# ===============================================================

# === Importar librerías necesarias ===
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# === Parámetros básicos ===
fs = 2000.0   # Frecuencia de muestreo (Hz)
T = 1.0       # Duración de la señal (segundos)
t = np.arange(0, T, 1/fs)

# === Señal de prueba (compuesta + ruido) ===
# Componentes: 50 Hz, 300 Hz, 800 Hz
sig_clean = 1.0*np.sin(2*np.pi*50*t) + 0.6*np.sin(2*np.pi*300*t) + 0.3*np.sin(2*np.pi*800*t)

# Añadimos ruido blanco
np.random.seed(0)
noise = 0.8*np.random.normal(size=t.shape)
sig = sig_clean + noise

# === Función auxiliar para calcular FFT ===
def compute_fft(x, fs):
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    mag = np.abs(X) / N
    return freqs, mag

# === Diseño de filtros ===

# 1. Filtro pasa bajos Butterworth (IIR)
b_lp, a_lp = signal.butter(N=4, Wn=150/(fs/2), btype='low')

# 2. Filtro pasa altos Butterworth (IIR)
b_hp, a_hp = signal.butter(N=4, Wn=200/(fs/2), btype='high')

# 3. Filtro pasa bandas Butterworth (IIR)
b_bp, a_bp = signal.butter(N=4, Wn=[100/(fs/2), 400/(fs/2)], btype='band')

# 4. Filtro FIR pasa bajos con ventana de Hamming
fir_lp = signal.firwin(numtaps=101, cutoff=150, fs=fs, window='hamming')

# === Aplicación de los filtros ===
sig_lp = signal.filtfilt(b_lp, a_lp, sig)
sig_hp = signal.filtfilt(b_hp, a_hp, sig)
sig_bp = signal.filtfilt(b_bp, a_bp, sig)
sig_fir_lp = signal.filtfilt(fir_lp, [1.0], sig)

# === Graficar señales en el tiempo ===
plt.figure(figsize=(10,4))
plt.plot(t, sig, label='Señal original')
plt.title("Señal compuesta con ruido (dominio del tiempo)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.xlim(0, 0.1)
plt.grid(True)
plt.show()

# === Espectro de la señal original ===
freqs_sig, mag_sig = compute_fft(sig, fs)
plt.figure(figsize=(10,4))
plt.plot(freqs_sig, mag_sig)
plt.title("Espectro de la señal original")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Magnitud")
plt.xlim(0, 1000)
plt.grid(True)
plt.show()

# === Respuestas en frecuencia de los filtros ===
filters = {
    "Lowpass IIR": (b_lp, a_lp),
    "Highpass IIR": (b_hp, a_hp),
    "Bandpass IIR": (b_bp, a_bp),
    "Lowpass FIR": (fir_lp, [1.0])
}

for name, (b, a) in filters.items():
    w, h = signal.freqz(b, a, worN=8000, fs=fs)
    plt.figure(figsize=(10,4))
    plt.plot(w, 20*np.log10(np.abs(h)))
    plt.title(f"Respuesta en frecuencia - {name}")
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud [dB]")
    plt.grid(True)
    plt.show()

# === Comparación: Señal original vs Lowpass (IIR y FIR) ===
plt.figure(figsize=(10,4))
plt.plot(t, sig, label='Original')
plt.plot(t, sig_lp, label='Lowpass IIR')
plt.plot(t, sig_fir_lp, label='Lowpass FIR')
plt.title("Comparativa en el dominio del tiempo (Lowpass IIR vs FIR)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.xlim(0, 0.1)
plt.legend()
plt.grid(True)
plt.show()

# === Comparación espectral: Original vs Bandpass ===
freqs_bp, mag_bp = compute_fft(sig_bp, fs)
plt.figure(figsize=(10,4))
plt.plot(freqs_sig, mag_sig, label='Original')
plt.plot(freqs_bp, mag_bp, label='Bandpass filtrada')
plt.title("Comparativa espectral: señal original vs filtrada (Bandpass)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Magnitud")
plt.xlim(0, 1000)
plt.legend()
plt.grid(True)
plt.show()
