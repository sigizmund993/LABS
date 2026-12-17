import numpy as np
import matplotlib.pyplot as plt


A2 = 8.1976        
f2 = 0.2015        
phi2 = -1.9810      

A1 = 13.2880       
f1 = 1.0731        
phi1 = -0.5684  

t_max = 5.0    
t = np.linspace(0, t_max, 5000)

U2 = A2 * np.sin(2 * np.pi * f2 * t + phi2)
U1 = A1 * np.sin(2 * np.pi * f1 * t + phi1)

plt.figure(figsize=(9, 9))

plt.plot(U2, U1, color='darkviolet', linewidth=1.5, alpha=0.8, label=f'$U_1(U_2)$')


plt.title('фигура Лиссажу', fontsize=14, pad=15)
plt.xlabel('$U_2$, мВ', fontsize=12)
plt.ylabel('$U_1$, мВ', fontsize=12)

plt.xlim(-A2 * 1.1, A2 * 1.1)
plt.ylim(-A1 * 1.1, A1 * 1.1)

plt.grid(True, linestyle='--', alpha=0.5)


plt.savefig("lissagu.png", dpi=300, bbox_inches='tight')

plt.show()
