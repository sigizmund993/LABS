import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import data
x = data.t_b
y = data.u_b

x_raw = np.array(x)
y_raw = np.array(y)

def sine_func(x, A, f, phi, C):
    return A * np.sin(2 * np.pi * f * x + phi) + C

try:
    dx = np.mean(np.diff(x_raw))
    fft_freqs = np.fft.fftfreq(len(x_raw), d=dx)
    fft_vals = np.fft.fft(y_raw)
    idx = np.argmax(np.abs(fft_vals[1:len(fft_vals)//2])) + 1
    guess_f = abs(fft_freqs[idx])
except Exception:
    guess_f = 1.0 / (x_raw.max() - x_raw.min())

guess_A = (y_raw.max() - y_raw.min()) / 2
guess_C = np.mean(y_raw)
guess_phi = 0.0

p0 = [guess_A, guess_f, guess_phi, guess_C]


popt, pcov = curve_fit(sine_func, x_raw, y_raw, p0=p0, maxfev=10000)
fit_A, fit_f, fit_phi, fit_C = popt

print(f"A {fit_A:.4f}")
print(f"f {fit_f:.4f}")
print(f"phi {fit_phi:.4f}")
print(f"C {fit_C:.4f}\n")

x_fit = np.linspace(x_raw.min(), x_raw.max(), 1000)
y_fit = sine_func(x_fit, *popt)

plt.figure(figsize=(10, 6)) 

plt.scatter(x_raw, y_raw, color='red')

plt.plot(x_fit, y_fit, color='blue', linewidth=2)

plt.grid(True, linestyle='--', alpha=0.6) 
plt.xlabel("t, мс")
plt.ylabel("U, мВ")
output_filename = 'sinusoidal_fit.png'
equation_text = (
    f"$y = {fit_A:.4f} \\cdot \\sin(2\\pi \\cdot {fit_f:.4f} \\cdot x "
    f"{'+' if fit_phi >= 0 else '-'} {abs(fit_phi):.4f}) "
    f"{'+' if fit_C >= 0 else '-'} {abs(fit_C):.4f}$"
)
print(equation_text)
plt.savefig("graph_b.png", dpi=300, bbox_inches='tight')
plt.show()
