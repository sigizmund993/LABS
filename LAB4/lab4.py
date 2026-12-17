import csv
import math
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


DATA_FILE = HERE / "data.txt"
COL_U1 = ("U1",)
COL_U2 = ("U2", "U")
AUTHOR = "Медведев Семён"
DATE = ""

EPS_U = 0.05
R_BANK = 400.0
GAMMA = 0.2
M_BANK = 900.0
MIN_DU = 0.02
RN_MAX = 1000.0

ERR_METHOD = "max"

OUT_DOCX = HERE / "ЛР№4.docx"


def _num(s):
    return float(str(s).strip().replace(",", "."))


def load_lmicro(path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    hdr = next(i for i, l in enumerate(lines) if re.search(r"(^|\s)U1(\s|$)", l))
    heads = [(m.group(), (m.start() + m.end()) / 2) for m in re.finditer(r"\S+", lines[hdr])]
    cols = {h: [] for h, _ in heads}
    for line in lines[hdr + 1:]:
        toks = list(re.finditer(r"\S+", line))
        if not toks:
            continue
        row = {}
        for t in toks:
            c = (t.start() + t.end()) / 2
            row[min(heads, key=lambda h: abs(h[1] - c))[0]] = _num(t.group())
        for h, _ in heads:
            cols[h].append(row.get(h, np.nan))
    return {k: np.array(v, float) for k, v in cols.items()}


def load_table(rows):
    rows = [r for r in rows if any(str(c).strip() for c in r if c is not None)]
    head = [str(h).strip() for h in rows[0]]
    out = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            try:
                out[h].append(_num(v))
            except (TypeError, ValueError):
                out[h].append(np.nan)
    return {k: np.array(v, float) for k, v in out.items()}


def load(path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".xlsx":
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True).active
        return load_table(list(ws.iter_rows(values_only=True)))
    if ext == ".csv":
        text = path.read_text(encoding="utf-8-sig")
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,\t")
        return load_table(list(csv.reader(text.splitlines(), dialect)))
    return load_lmicro(path)


def pick(cols, names):
    for n in names:
        if n in cols and np.isfinite(cols[n]).any():
            return cols[n]
    raise KeyError(f"нет колонки {names}; есть: {list(cols)}")


def decimals_for(dx):
    if not dx or not math.isfinite(dx):
        return 3
    e = math.floor(math.log10(abs(dx)))
    nd = 2 if int(abs(dx) / 10 ** e) in (1, 2) else 1
    d = nd - 1 - e
    r = round(abs(dx), d)
    if r and math.floor(math.log10(r)) > e:
        e = math.floor(math.log10(r))
        d = 2 - 1 - e
    return d


def f(x, d):
    if d < 0:
        x = round(x, d)
        d = 0
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def g(x, n=4):
    if not x or not math.isfinite(x):
        return f(x, 0) if math.isfinite(x) else "—"
    s = f(x, n - 1 - math.floor(math.log10(abs(x))))
    return s.rstrip("0").rstrip(",") if "," in s else s


def pm(x, dx, unit=""):
    d = decimals_for(dx)
    s = f"({f(x, d)} ± {f(dx, d)})"
    return s + (f" {unit}" if unit else "")


def pm_cell(x, dx):
    d = decimals_for(dx)
    return f"{f(x, d)} ± {f(dx, d)}"


def interval(x, dx, unit=""):
    d = decimals_for(dx)
    s = f"[{f(x - dx, d)}; {f(x + dx, d)}]"
    return s + (f" {unit}" if unit else "")


def overlap(a, da, b, db):
    return abs(a - b) <= da + db


data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_FILE
cols = load(data_path)
U1_all, U2_all = pick(cols, COL_U1), pick(cols, COL_U2)
ok = np.isfinite(U1_all) & np.isfinite(U2_all) & (U1_all - U2_all > MIN_DU) & (U2_all > 0)
n_dropped = int((~ok).sum())
U1, U2 = U1_all[ok], U2_all[ok]

r, dr = R_BANK, GAMMA * M_BANK / 100
bad_Rn = U2 * r / (U1 - U2)
over = (bad_Rn > RN_MAX) if RN_MAX else np.zeros(len(U1), bool)
dropped_over = sorted(bad_Rn[over])
U1, U2 = U1[~over], U2[~over]
eps_r = dr / r

I = (U1 - U2) / r
Rn = U2 / I
Pn = U2 * I
Pi = U1 * I
eta = U2 / U1

order = np.argsort(Rn)
U1, U2, I, Rn, Pn, Pi, eta = (a[order] for a in (U1, U2, I, Rn, Pn, Pi, eta))
n = len(Rn)

RSS = ERR_METHOD == "rss"


def comb(*terms):
    if RSS:
        return np.sqrt(sum(np.square(t) for t in terms))
    return sum(np.abs(t) for t in terms)


dU1, dU2 = EPS_U * U1, EPS_U * U2
d_diff = comb(dU1, dU2)
eps_I = comb(d_diff / (U1 - U2), eps_r)
eps_Rn = comb(EPS_U, eps_I)
eps_Pn = comb(EPS_U, eps_I)
eps_Pi = comb(EPS_U, eps_I)
eps_eta = np.full(n, float(comb(EPS_U, EPS_U)))
dI, dRn, dPn, dPi, deta = eps_I * I, eps_Rn * Rn, eps_Pn * Pn, eps_Pi * Pi, eps_eta * eta


E = U1.mean()
sE = U1.std(ddof=0)
dE_rand = sE / math.sqrt(n)
dE_instr = EPS_U * E
dE = math.sqrt(dE_instr ** 2 + dE_rand ** 2)


P_th = E ** 2 / (4 * r)
eps_P_th = float(comb(2 * dE / E, eps_r))
dP_th = eps_P_th * P_th

k = int(np.argmax(Pn))
Rn_m, dRn_m, Pn_m, dPn_m, eta_m, deta_m = Rn[k], dRn[k], Pn[k], dPn[k], eta[k], deta[k]
ok_R = overlap(Rn_m, dRn_m, r, dr)
ok_P = overlap(Pn_m, dPn_m, P_th, dP_th)
ok_eta = abs(eta_m - 0.5) <= deta_m


def theory(R):
    return dict(U=E * R / (R + r), I=E / (R + r), eta=R / (R + r),
                Pn=E ** 2 * R / (R + r) ** 2, Pi=E ** 2 / (R + r))


th = theory(Rn)
hit_U = np.mean(np.abs(U2 - th["U"]) <= dU2) * 100
hit_P = np.mean(np.abs(Pn - th["Pn"]) <= dPn) * 100

rows5 = sorted(set(np.round(np.linspace(0, n - 1, min(5, n))).astype(int)))
if k not in rows5 and len(rows5) >= 3:
    rows5[int(np.argmin([abs(i - k) for i in rows5[1:-1]])) + 1] = k
    rows5 = sorted(set(rows5))


print(f"Файл: {data_path.name}; точек: {n} (отброшено: холостой ход {n_dropped}, Rн > Rmax {len(dropped_over)})")
print(f"r = {pm(r, dr, 'Ом')},  δr = {eps_r*100:.1f} %")
print(f"E = {pm(E, dE, 'В')},  σ(U1) = {g(sE, 2)} В, Δслуч = {g(dE_rand, 2)} В")
print(f"Rн: {Rn.min():.1f} … {Rn.max():.1f} Ом")
print(f"max Pн (эксп): Pн = {pm(Pn_m*1e3, dPn_m*1e3, 'мВт')} при Rн = {pm(Rn_m, dRn_m, 'Ом')}, "
      f"η = {pm(eta_m, deta_m)}")
print(f"теория: Rн = r = {pm(r, dr, 'Ом')}, Pmax = E²/4r = {pm(P_th*1e3, dP_th*1e3, 'мВт')}, η = 0,5")
print(f"совпадение: Rн {ok_R}, Pmax {ok_P}, η {ok_eta}; в пределах погрешности с теорией: "
      f"Uн {hit_U:.0f} %, Pн {hit_P:.0f} % точек")

with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, delimiter=";")
    w.writerow(["N", "U1_V", "dU1_V", "U2_V", "dU2_V", "I_mA", "dI_mA", "Rn_Ohm", "dRn_Ohm",
                "Pn_mW", "dPn_mW", "Pi_mW", "dPi_mW", "eta", "deta"])
    for i in range(n):
        w.writerow([i + 1, U1[i], dU1[i], U2[i], dU2[i], I[i] * 1e3, dI[i] * 1e3, Rn[i], dRn[i],
                    Pn[i] * 1e3, dPn[i] * 1e3, Pi[i] * 1e3, dPi[i] * 1e3, eta[i], deta[i]])

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "font.size": 11, "mathtext.fontset": "dejavuserif",
                     "axes.spines.top": False, "axes.spines.right": False})
Rg = np.linspace(0, Rn.max() * 1.03, 400)
tg = theory(Rg)
X_MAX = Rn.max() * 1.05


def series(ax, y, dy, color, marker, label):
    ax.errorbar(Rn, y, xerr=dRn, yerr=dy, fmt=marker, ms=5, mfc="white", mec=color, mew=1.1,
                ecolor=color, elinewidth=0.6, alpha=0.9, capsize=0, label=label)


def style(ax):
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(bottom=0)
    ax.grid(ls=":", lw=0.6, color="0.7")
    ax.legend(frameon=False, fontsize=10)


fig, axs = plt.subplots(3, 1, figsize=(7.5, 9.5), sharex=True)
panels = [
    (U2, dU2, tg["U"], "а", "Uн — напряжение на нагрузке, В", "#6c3483", "s"),
    (I * 1e3, dI * 1e3, tg["I"] * 1e3, "б", "Iн — сила тока в цепи, мА", "#ca6f1e", "^"),
    (eta, deta, tg["eta"], "в", "η — КПД цепи", "#148f77", "D"),
]
for ax, (y, dy, yt, letter, ylab, c, m) in zip(axs, panels):
    ax.plot(Rg, yt, "-", color="0.45", lw=1.2, label="теория", zorder=1)
    series(ax, y, dy, c, m, "эксперимент")
    ax.set_title(letter + ")", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel(ylab)
    style(ax)
axs[-1].set_xlabel("Rн — сопротивление нагрузки (реостата), Ом")
fig.tight_layout()
fig.savefig(HERE / "graphs_U_I_eta.png", dpi=200)

fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(Rg, tg["Pi"] * 1e3, "-", color="0.45", lw=1.2, label="теория", zorder=1)
ax.plot(Rg, tg["Pn"] * 1e3, "-", color="0.45", lw=1.2, zorder=1)
series(ax, Pi * 1e3, dPi * 1e3, "#1f618d", "o", "Pи — полная мощность")
series(ax, Pn * 1e3, dPn * 1e3, "#ca6f1e", "s", "Pн — полезная мощность")
ax.axvline(Rn_m, color="#ca6f1e", lw=0.8, ls="--", zorder=0)
ax.plot(Rn_m, Pn_m * 1e3, "o", ms=15, mfc="none", mec="black", mew=1.4)
ax.set_xlabel("Rн — сопротивление нагрузки (реостата), Ом")
ax.set_ylabel("P — мощность, мВт")
style(ax)
fig.tight_layout()
fig.savefig(HERE / "graphs_P.png", dpi=200)


from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

doc = Document()
for el in doc.styles.element.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}lang"):
    for a in ("val", "eastAsia"):
        el.set(f"{{http://schemas.openxmlformats.org/wordprocessingml/2006/main}}{a}", "ru-RU")
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(1.5)
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.paragraph_format.space_after = Pt(3)
C = WD_ALIGN_PARAGRAPH.CENTER


def p(text="", bold=False, italic=False, align=None, size=None):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold, run.italic = bold, italic
    if size:
        run.font.size = Pt(size)
    if align is not None:
        par.alignment = align
    return par


def lab(label, text):
    par = doc.add_paragraph()
    par.add_run(label).bold = True
    par.add_run(text)
    return par


def h(text):
    par = p(text, bold=True, size=13)
    par.paragraph_format.space_before = Pt(10)
    return par


def formula(text):
    return p(text, align=C)


def table(header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for c, txt in zip(t.rows[0].cells, header):
        c.text = ""
        c.paragraphs[0].add_run(txt).bold = True
        c.paragraphs[0].alignment = C
    for row in rows:
        cells = t.add_row().cells
        for c, txt in zip(cells, row):
            c.text = str(txt)
            c.paragraphs[0].alignment = C
    for row in t.rows:
        for c in row.cells:
            for par in c.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(10)
    return t


def picture(path, caption, width=16):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = C
    p(caption, italic=True, align=C, size=11)


pct = lambda x: f"{x*100:.1f}".replace(".", ",") + " %"


def sf(*terms):
    if RSS:
        return "√(" + " + ".join(f"({t})²" if (" " in t or "/" in t or "·" in t) else f"{t}²"
                                 for t in terms) + ")"
    return " + ".join(terms)


p("Физико-математический лицей №30, Санкт-Петербург", italic=True, align=C, size=11)
p("Лабораторная работа № 4", bold=True, align=C, size=14)
p("Мощность и КПД полной цепи постоянного тока", bold=True, align=C, size=14)
p(AUTHOR + (f", {DATE}" if DATE else ""), align=C)

lab("Цель работы: ", "исследовать реальную электрическую цепь постоянного тока, определить "
    "мощность и КПД цепи.")
lab("Оборудование: ", f"устройство сопряжения с клеммой питания U и датчиками напряжения V1 и V2, "
    f"резистор r ≈ {f(r, 0)} Ом (магазин сопротивлений, класс точности {f(GAMMA, 1)}, "
    f"xmax = {f(M_BANK, 0)} Ом), "
    "реостат Rн (Rmax ≈ 1 кОм), соединительные провода.")

h("Схема установки")
picture(HERE / "scheme.png", "Схема установки", width=3.2)

h("Порядок выполнения работы")
for s in ["1. Собрать схему, выставить на магазине r = "
          f"{f(r, 0)} Ом.",
          "2. Плавно перемещая ползунок реостата от одного края до другого, записывать показания "
          "V1 и V2 не менее 10 секунд.",
          "3. Рассчитать Iн, Rн, Pн, Pи, η для каждой точки и построить графики.",
          "4. Рассчитать погрешности."]:
    p(s)


h("Формулы для расчёта величин")
formula("E = U1  [В];   Uн = U2  [В]")
formula("Iн = (U1 − U2) / r  [В/Ом = А]")
formula("Rн = Uн / Iн  [В/А = Ом]")
formula("Pн = Uн · Iн  [В·А = Вт]")
formula("Pи = E · Iн  [В·А = Вт]")
formula("η = Pн / Pи = Uн / E  [Вт/Вт, безразмерная]")


h("Источники погрешностей")
p(f"1. Датчики напряжения V1, V2: класс точности в паспорте не указан, прибор внеклассный "
  f"(погрешность больше 4 %), принимаем δU = {f(EPS_U*100, 0)} %, ΔU = {f(EPS_U, 2)}·U [В]. "
  f"Погрешность отсчёта (половина младшего разряда, 5·10⁻⁶ В) много меньше и не учитывается.")
p(f"2. Магазин сопротивлений: K = {f(GAMMA, 1)}, xmax = {f(M_BANK, 0)} Ом; "
  f"Δr = K·xmax/100 = {f(GAMMA, 1)}·{f(M_BANK, 0)} Ом/100 = {g(dr)} Ом, δr = {pct(eps_r)}.")
p(f"3. Случайная погрешность E (n = {n} показаний U1): σ = √(Σ(U1i − Ū1)²/n) = {g(sE, 2)} В, "
  f"σ/√n = {g(dE_rand, 2)} В; ΔEинстр = {f(EPS_U, 2)}·{g(E)} В = {g(dE_instr, 3)} В; "
  f"ΔE = √(ΔEинстр² + (σ/√n)²) = {g(dE, 3)} В"
  + (" — случайной погрешностью можно пренебречь." if dE_rand < 0.2 * dE_instr else "."))
p("4. Iн, Rн, Pн, Pи, η — косвенные измерения: погрешности по правилам для произведения и "
  "частного (складываются относительные) и разности (складываются абсолютные).")


h("Вывод формул погрешностей")
formula("δA = ΔA/A = " + ("√((a·δx)² + (b·δy)²)" if RSS else "|a|·δx + |b|·δy")
        + ";   Δ(x − y) = " + ("√(Δx² + Δy²)" if RSS else "Δx + Δy"))
formula("ln Iн = ln(U1 − U2) − ln r   ⇒   dIн/Iн = (dU1 − dU2)/(U1 − U2) − dr/r")
formula(f"Δ(U1 − U2) = {sf('ΔU1', 'ΔU2')}  [В];   δI = {sf('Δ(U1 − U2)/(U1 − U2)', 'Δr/r')};   ΔIн = δI·Iн  [А]")
formula(f"ln Rн = ln Uн − ln Iн   ⇒   δRн = {sf('δU', 'δI')};   ΔRн = δRн·Rн  [Ом]")
formula(f"ln Pн = ln Uн + ln Iн   ⇒   δPн = {sf('δU', 'δI')};   ΔPн = δPн·Pн  [Вт]")
formula(f"ln Pи = ln E + ln Iн   ⇒   δPи = {sf('δU', 'δI')};   ΔPи = δPи·Pи  [Вт]")
formula(f"ln η = ln Uн − ln E   ⇒   δη = {sf('δU', 'δU')} = {'√2·δU' if RSS else '2δU'} = "
        f"{pct(eps_eta[0])};   Δη = δη·η")
formula("ΔE = √(ΔEинстр² + (σ/√n)²)  [В]")
formula(f"ln Pmax = 2·ln E − ln r − ln 4   ⇒   δPmax = {sf('2·δE', 'δr')};   ΔPmax = δPmax·Pmax  [Вт]")


h("Результаты измерений")
p("Пять точек из всего диапазона с погрешностями", italic=True, align=C, size=11)
table(["№", "U1 = E, В", "Uн, В", "Iн, мА", "Rн, Ом", "Pн, мВт", "Pи, мВт", "η"],
      [[i + 1, pm_cell(U1[i], dU1[i]), pm_cell(U2[i], dU2[i]), pm_cell(I[i]*1e3, dI[i]*1e3),
        pm_cell(Rn[i], dRn[i]), pm_cell(Pn[i]*1e3, dPn[i]*1e3), pm_cell(Pi[i]*1e3, dPi[i]*1e3),
        pm_cell(eta[i], deta[i])] for i in rows5])

picture(HERE / "graphs_U_I_eta.png",
        "Зависимости Uн(Rн) (а), Iн(Rн) (б), η(Rн) (в); сплошная линия — теория")
picture(HERE / "graphs_P.png",
        "Зависимости Pн(Rн) и Pи(Rн); кольцом и штриховой линией отмечен максимум Pн")


h("Максимальная полезная мощность")
p("Теория. Pн = Iн²·Rн = E²·Rн/(Rн + r)². Приравниваем производную к нулю:")
formula("dPн/dRн = E²·[(Rн + r)² − 2Rн(Rн + r)]/(Rн + r)⁴ = E²·(r − Rн)/(Rн + r)³ = 0  ⇒  Rн = r")
formula("Pmax = E²·r/(2r)² = E²/(4r);   η(Rн = r) = r/(r + r) = 0,5")
p(f"E = {pm(E, dE, 'В')}, δE = {pct(dE/E)};  r = {pm(r, dr, 'Ом')}, δr = {pct(eps_r)}")
p(f"Pmax = ({g(E)} В)²/(4·{f(r, 0)} Ом) = {g(P_th*1e3)} мВт;  δPmax = {sf('2·' + pct(dE/E), pct(eps_r))} = "
  f"{pct(eps_P_th)};  ΔPmax = {g(dP_th*1e3, 2)} мВт  ⇒  Pmax(теор) = {pm(P_th*1e3, dP_th*1e3, 'мВт')}")
p(f"Эксперимент. Наибольшая полезная мощность получена в точке № {k+1}: "
  f"Pн = {pm(Pn_m*1e3, dPn_m*1e3, 'мВт')} при Rн = {pm(Rn_m, dRn_m, 'Ом')}, "
  f"КПД η = {pm(eta_m, deta_m)}.")


h("Результаты")
table(["Величина", "Значение", "δ", "Интервал"], [
    ["ЭДС E (среднее U1)", pm(E, dE, "В"), pct(dE / E), interval(E, dE, "В")],
    ["Сопротивление резистора r", pm(r, dr, "Ом"), pct(eps_r), interval(r, dr, "Ом")],
    ["Rн при max Pн (эксп.)", pm(Rn_m, dRn_m, "Ом"), pct(dRn_m / Rn_m), interval(Rn_m, dRn_m, "Ом")],
    ["Pн max (эксп.)", pm(Pn_m*1e3, dPn_m*1e3, "мВт"), pct(dPn_m / Pn_m), interval(Pn_m*1e3, dPn_m*1e3, "мВт")],
    ["Pmax = E²/(4r) (теор.)", pm(P_th*1e3, dP_th*1e3, "мВт"), pct(eps_P_th), interval(P_th*1e3, dP_th*1e3, "мВт")],
    ["η при max Pн (эксп.)", pm(eta_m, deta_m), pct(deta_m / eta_m), interval(eta_m, deta_m)],
    ["η при Rн = r (теор.)", "0,5", "—", "—"],
])
p("")
p(f"Сравнение. Rн при максимуме: эксперимент {interval(Rn_m, dRn_m, 'Ом')}, теория "
  f"Rн = r ∈ {interval(r, dr, 'Ом')} — интервалы "
  + ("пересекаются, значения совпадают в пределах погрешности. " if ok_R else
     "не пересекаются. ")
  + f"Максимальная мощность: эксперимент {interval(Pn_m*1e3, dPn_m*1e3, 'мВт')}, теория "
  f"{interval(P_th*1e3, dP_th*1e3, 'мВт')} — "
  + ("совпадают в пределах погрешности. " if ok_P else "не совпадают. ")
  + f"КПД при максимуме мощности {interval(eta_m, deta_m)} "
  + ("содержит теоретическое значение 0,5." if ok_eta else "не содержит теоретическое значение 0,5."))


h("Ответы на дополнительные вопросы")
p("1. Вид графиков. Источник E, резистор r и нагрузка Rн соединены последовательно, по закону Ома:")
formula("Iн = E/(Rн + r);   Uн = E·Rн/(Rн + r);   η = Rн/(Rн + r);")
formula("Pи = E²/(Rн + r);   Pн = E²·Rн/(Rн + r)²")
p("Ток максимален при Rн = 0 (короткое замыкание, Iкз = E/r) и убывает обратно пропорционально "
  "Rн + r. Напряжение на нагрузке растёт от 0 и стремится к E при Rн → ∞, потому что падение "
  "напряжения на r (Iн·r) уменьшается вместе с током. КПД растёт от 0 и стремится к 1 по той же "
  "причине: η = Uн/E. Полная мощность Pи пропорциональна току и монотонно убывает. Полезная "
  "мощность равна нулю при Rн = 0 (Uн = 0) и стремится к нулю при Rн → ∞ (Iн → 0), поэтому "
  f"между ними у неё есть максимум. Теоретические кривые на графиках проходят через кресты "
  f"погрешностей: для Uн(Rн) — у {f(hit_U, 0)} % точек, для Pн(Rн) — у {f(hit_P, 0)} % точек.")
p(f"2. Наибольшая мощность выделяется при Rн = r (вывод выше), при этом η = 0,5: половина "
  f"мощности источника выделяется на резисторе r. Сопротивление самой клеммы питания мало: "
  f"U1 менялось лишь от {g(U1.min())} до {g(U1.max())} В. В работе максимум получен при "
  f"Rн = {pm(Rn_m, dRn_m, 'Ом')}, r = {pm(r, dr, 'Ом')}, КПД в этой точке η = {pm(eta_m, deta_m)}.")
p("3. Наибольший КПД (Rн ≫ r) нужен там, где передаются большие мощности и важны потери энергии: "
  "электростанции и линии электропередачи, питание двигателей, нагревателей, зарядка "
  "аккумуляторов. Наибольшая выделяемая мощность (согласование, Rн = r) нужна в слаботочных "
  "цепях, где энергии мало и важно передать её нагрузке как можно больше, а потери не важны: "
  "антенна и вход радиоприёмника, усилитель и громкоговоритель, линии связи, датчики.")


h("Вывод")
p(f"1. В диапазоне Rн = {f(Rn.min(), 0)} … {f(Rn.max(), 0)} Ом ток убывает, Uн и η растут, Pи "
  f"убывает, как и следует из закона Ома Iн = E/(Rн + r): теоретические кривые "
  f"проходят через кресты погрешностей у {f(min(hit_U, hit_P), 0)} % точек.")
p(f"2. Максимум полезной мощности Pн = {pm(Pn_m*1e3, dPn_m*1e3, 'мВт')} получен при "
  f"Rн = {pm(Rn_m, dRn_m, 'Ом')}, η = {pm(eta_m, deta_m)}; теория: Rн = r = {pm(r, dr, 'Ом')}, "
  f"Pmax = E²/(4r) = {pm(P_th*1e3, dP_th*1e3, 'мВт')}, η = 0,5 — "
  + ("совпадает в пределах погрешности." if (ok_R and ok_P and ok_eta) else
     "совпадает не полностью: " + ", ".join(
         s for s, o in [("Rн", ok_R), ("Pmax", ok_P), ("η", ok_eta)] if not o)
     + " вне пределов погрешности."))

doc.save(OUT_DOCX)
print(f"Отчёт: {OUT_DOCX.name}; графики: graphs_U_I_eta.png, graphs_P.png; таблица: results.csv")
