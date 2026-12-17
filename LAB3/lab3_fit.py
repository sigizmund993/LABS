import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from scipy import stats

ws = openpyxl.load_workbook("data_table.xlsx", data_only=True)["Sheet1"]
rows = range(2, ws.max_row + 1)
I = np.array([ws.cell(i, 1).value for i in rows], float) 
U = np.array([ws.cell(i, 2).value for i in rows], float) 
U1 = np.array([ws.cell(i, 3).value for i in rows], float)

R_RES, DR = 1000.0, 18.0       
EPS_U = 0.05                   
eps_r = DR / R_RES

dU = EPS_U * U                 
eps_I = EPS_U * (U1 + U) / (U1 - U) + eps_r  
dI = eps_I * (U1 - U) / R_RES                            

n = len(I)
lr = stats.linregress(I, U)
k, b, r2 = lr.slope, lr.intercept, lr.rvalue ** 2
t = stats.t.ppf(0.975, n - 2)                            
dk, db = t * lr.stderr, t * lr.intercept_stderr         

eps = b
d_eps = db + EPS_U * eps
r_in = abs(k)
d_r_in = dk + DR
I_sc = b / r_in
d_I_sc = (d_eps / eps + d_r_in / r_in) * I_sc

print(f"n {n}, t(0.95; {n-2}) = {t:.3f}")
print(f"k {k:.1f} ± {dk:.1f} Ом")
print(f"b {b:.4f} ± {db:.4f} В")
print(f"e ({eps:.2f} ± {d_eps:.2f}) В")
print(f"r in ({r_in:.0f} ± {d_r_in:.0f}) Ом")
print(f"I кз ({I_sc*1e3:.2f} ± {d_I_sc*1e3:.2f}) мА")
print(f"R2 {r2:.5f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(I * 1e3, U, xerr=dI * 1e3, yerr=dU, fmt="o", ms=4, capsize=2,
            elinewidth=0.8, label="измерения")
x = np.linspace(0, I_sc * 1.05, 100)
ax.plot(x * 1e3, k * x + b, "r--",
        label=f"U = {k:.1f}·I + {b:.3f}  (U в В, I в А)\n$R^2$ = {r2:.5f}")
ax.plot([0, I_sc * 1e3], [eps, 0], "ko", ms=6)
ax.annotate(f"ε = {eps:.2f} В", (0, eps), textcoords="offset points", xytext=(10, 4))
ax.annotate(f"$I_{{кз}}$ = {I_sc*1e3:.2f} мА", (I_sc * 1e3, 0),
            textcoords="offset points", xytext=(-105, 8))
ax.set_xlim(0, I_sc * 1.05e3)
ax.set_ylim(0, eps * 1.1)
ax.set_xlabel("I, мА")
ax.set_ylabel("U, В")
ax.set_title("ВАХ полной цепи")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("vah.png", dpi=200)
plt.show()
