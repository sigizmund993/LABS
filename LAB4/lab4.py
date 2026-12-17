import csv
import math
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


DATA_FILE = HERE / "data.txt"
COL_U1 = ("U1",)
COL_U2 = ("U2", "U")
AUTHOR = "Минтаиров Федор"
DATE = ""

EPS_U = 0.05
R_BANK = 400.0
GAMMA = 0.2
M_BANK = 9000.0
MIN_DU = 0.02
RN_MAX = 1000.0

TABLE_ROWS = None

P_CONF = 0.95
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
sE = U1.std(ddof=1) if n > 1 else 0.0
t_st = stats.t.ppf((1 + P_CONF) / 2, n - 1) if n > 1 else float("nan")
dE_rand = t_st * sE / math.sqrt(n) if n > 1 else 0.0
dE_instr = EPS_U * E
dE = float(comb(dE_instr, dE_rand))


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


if TABLE_ROWS:
    rows5 = [i - 1 for i in TABLE_ROWS]
else:
    rows5 = sorted(set(np.round(np.linspace(0, n - 1, min(5, n))).astype(int)))
    if k not in rows5 and len(rows5) >= 3:
        rows5[int(np.argmin([abs(i - k) for i in rows5[1:-1]])) + 1] = k
        rows5 = sorted(set(rows5))
ex = k


print(f"Файл: {data_path.name}; точек: {n} (отброшено: холостой ход {n_dropped}, Rн > Rmax {len(dropped_over)})")
print(f"r = {pm(r, dr, 'Ом')},  εr = {eps_r*100:.1f} %")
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

plt.rcParams.update({"font.size": 10})
Rg = np.linspace(0, Rn.max() * 1.03, 400)
tg = theory(Rg)
eb = dict(fmt="o", ms=3.5, capsize=2, elinewidth=0.6, ecolor="0.55")
X_MAX = Rn.max() * 1.05

fig, axs = plt.subplots(3, 1, figsize=(8, 11))
panels = [
    (U2, dU2, tg["U"], "а) Uн(Rн)", "Uн, В", "C0"),
    (I * 1e3, dI * 1e3, tg["I"] * 1e3, "б) Iн(Rн)", "Iн, мА", "C3"),
    (eta, deta, tg["eta"], "в) η(Rн)", "η", "C2"),
]
for ax, (y, dy, yt, title, ylab, c) in zip(axs, panels):
    ax.errorbar(Rn, y, xerr=dRn, yerr=dy, color=c, label="эксперимент", **eb)
    ax.plot(Rg, yt, "k--", lw=1, label="теория")
    ax.set_title(title)
    ax.set_xlabel("Rн, Ом")
    ax.set_ylabel(ylab)
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "graphs_U_I_eta.png", dpi=200)

fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(Rn, Pi * 1e3, xerr=dRn, yerr=dPi * 1e3, color="C0", label="Pи", **eb)
ax.errorbar(Rn, Pn * 1e3, xerr=dRn, yerr=dPn * 1e3, color="C3", label="Pн", **eb)
ax.plot(Rg, tg["Pi"] * 1e3, "k--", lw=1, label="теория")
ax.plot(Rg, tg["Pn"] * 1e3, "k--", lw=1)
ax.plot(Rn_m, Pn_m * 1e3, "k*", ms=12)
ax.set_xlabel("Rн, Ом")
ax.set_ylabel("P, мВт")
ax.set_xlim(0, X_MAX)
ax.set_ylim(bottom=0)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "graphs_P.png", dpi=200)


from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

doc = Document()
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


e = ex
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
lab("Оборудование: ", f"устройство сопряжения с датчиками напряжения V1 и V2 (клемма питания U), "
    f"резистор r ≈ {f(r, 0)} Ом (магазин сопротивлений, класс точности {f(GAMMA, 1)}), "
    "реостат Rн (Rmax ≈ 1 кОм), соединительные провода.")

h("Схема установки")
picture(HERE / "scheme.png", "Рисунок 1. Схема установки", width=3.2)
p("Источником считается клемма питания U вместе с резистором r: напряжение на клемме (V1) играет "
  "роль ЭДС E, резистор r — роль внутреннего сопротивления источника. Нагрузка — реостат Rн; "
  "датчик V2 измеряет напряжение на нагрузке Uн. Амперметра в схеме нет: ток находится по "
  "падению напряжения на резисторе r.")

h("Порядок выполнения работы")
for s in ["1. Собрать схему (рис. 1), выставить на магазине r = "
          f"{f(r, 0)} Ом.",
          "2. Плавно перемещая ползунок реостата от одного края до другого, записывать показания "
          "V1 и V2 не менее 10 секунд.",
          "3. Рассчитать Iн, Rн, Pн, Pи, η для каждой точки и построить графики.",
          "4. Рассчитать погрешности."]:
    p(s)


h("Формулы для расчёта величин")
formula("E = U1;   Uн = U2")
formula("Iн = (U1 − U2) / r  — ток через r и через нагрузку (цепь последовательная)")
formula("Rн = Uн / Iн  — сопротивление нагрузки")
formula("Pн = Uн · Iн  — полезная мощность (выделяется на нагрузке)")
formula("Pи = E · Iн  — полная мощность источника")
formula("η = Pн / Pи = Uн / E  — КПД цепи")


h("Источники погрешностей")
p("Прямые измерения в работе — только показания датчиков V1, V2 и значение r. Все остальные "
  "величины (Iн, Rн, Pн, Pи, η) — косвенные, их погрешности получаются из погрешностей прямых "
  "измерений.")
p(f"1. Датчики напряжения V1 и V2 устройства сопряжения. Приборная относительная погрешность "
  f"εU = {f(EPS_U*100, 0)} %, поэтому ΔU1 = {f(EPS_U, 2)}·U1, ΔU2 = {f(EPS_U, 2)}·U2.")
p(f"2. Резистор r — магазин сопротивлений класса точности γ = {f(GAMMA, 1)} с максимальным "
  f"значением M = {f(M_BANK, 0)} Ом. Абсолютная погрешность магазина определяется классом "
  f"точности: Δr = γ·M/100 = {f(GAMMA, 1)}·{f(M_BANK, 0)}/100 = {g(dr)} Ом; "
  f"εr = Δr/r = {g(dr)}/{f(r, 0)} = {pct(eps_r)}. Итого r = {pm(r, dr, 'Ом')}.")
p(f"3. Случайная погрешность. За время опыта показания V1 менялись мало: среднее "
  f"E = {g(E)} В, среднеквадратичное отклонение σ = {g(sE, 2)} В. Случайная погрешность "
  f"среднего ΔEслуч = t·σ/√n = {g(t_st, 3)}·{g(sE, 2)}/√{n} = {g(dE_rand, 2)} В "
  f"(t — коэффициент Стьюдента для P = {f(P_CONF, 2)}, n = {n}); приборная "
  f"ΔEприб = {f(EPS_U, 2)}·{g(E)} = {g(dE_instr, 3)} В. "
  + ("Случайная погрешность много меньше приборной, поэтому для отдельных точек учитываем "
     "только приборную погрешность (для E учтены обе)." if dE_rand < 0.2 * dE_instr else
     "Случайная погрешность сравнима с приборной, поэтому для E учитываются обе."))
p("4. Rн реостата не имеет шкалы, поэтому не измеряется напрямую, а вычисляется по закону Ома "
  "(косвенное измерение).")


h("Вывод формул погрешностей")
p("Для величины вида A = x^a·y^b берём натуральный логарифм: ln A = a·ln x + b·ln y. "
  "Дифференцируем: dA/A = a·dx/x + b·dy/y. Заменяем дифференциалы погрешностями. "
  + ("Погрешности x и y независимы и случайны по знаку, поэтому складываем их квадратично:"
     if RSS else
     "Складываем модули слагаемых — берём самый неблагоприятный случай (метод границ, оценка "
     "погрешности сверху):"))
formula("εA = ΔA/A = " + ("√((a·εx)² + (b·εy)²)" if RSS else "|a|·εx + |b|·εy"))
p("Для разности двух измеренных величин погрешности складываются: Δ(x − y) = "
  + ("√(Δx² + Δy²)." if RSS else "Δx + Δy."))
p("1) Сила тока Iн = (U1 − U2)/r:", bold=True)
formula("ln Iн = ln(U1 − U2) − ln r   ⇒   dIн/Iн = (dU1 − dU2)/(U1 − U2) − dr/r")
formula(f"Δ(U1 − U2) = {sf('ΔU1', 'ΔU2')};   εI = {sf('Δ(U1 − U2)/(U1 − U2)', 'Δr/r')};   ΔIн = εI·Iн")
p("Знаменатель U1 − U2 — малая разность двух близких величин, поэтому при больших Rн "
  "(U2 → U1) относительная погрешность тока сильно растёт.")
p("2) Сопротивление нагрузки Rн = Uн/Iн:", bold=True)
formula(f"ln Rн = ln Uн − ln Iн   ⇒   εRн = {sf('εU', 'εI')};   ΔRн = εRн·Rн")
p("3) Полезная мощность Pн = Uн·Iн:", bold=True)
formula(f"ln Pн = ln Uн + ln Iн   ⇒   εPн = {sf('εU', 'εI')};   ΔPн = εPн·Pн")
p("4) Полная мощность Pи = E·Iн:", bold=True)
formula(f"ln Pи = ln E + ln Iн   ⇒   εPи = {sf('εU', 'εI')};   ΔPи = εPи·Pи")
p("5) КПД η = Uн/E:", bold=True)
formula(f"ln η = ln Uн − ln E   ⇒   εη = {sf('εU', 'εU')} = {'√2·εU' if RSS else '2εU'} = "
        f"{pct(eps_eta[0])};   Δη = εη·η")
p("6) ЭДС E (среднее по всем точкам) и теоретическая максимальная мощность Pmax = E²/(4r):",
  bold=True)
formula(f"ΔE = {sf('ΔEприб', 'ΔEслуч')};   ln Pmax = 2·ln E − ln r − ln 4   ⇒   "
        f"εPmax = {sf('2·εE', 'εr')};   ΔPmax = εPmax·Pmax")


h(f"Пример расчёта (точка № {e+1})")
p(f"U1 = {g(U1[e])} В;  ΔU1 = {f(EPS_U, 2)}·{g(U1[e])} = {g(dU1[e], 3)} В")
p(f"U2 = {g(U2[e])} В;  ΔU2 = {f(EPS_U, 2)}·{g(U2[e])} = {g(dU2[e], 3)} В")
p(f"Iн = ({g(U1[e])} − {g(U2[e])}) / {f(r, 0)} = {g(I[e]*1e3)} мА")
p(f"Δ(U1 − U2) = {sf(g(dU1[e], 3), g(dU2[e], 3))} = {g(d_diff[e], 3)} В;  "
  f"εI = {sf(f'{g(d_diff[e], 3)}/{g(U1[e] - U2[e])}', f'{g(dr)}/{f(r, 0)}')} = "
  f"{g(eps_I[e], 3)};  ΔIн = {g(eps_I[e], 3)}·{g(I[e]*1e3)} = {g(dI[e]*1e3, 2)} мА  ⇒  "
  f"Iн = {pm(I[e]*1e3, dI[e]*1e3, 'мА')}")
p(f"Rн = {g(U2[e])} / {g(I[e], 4)} = {g(Rn[e])} Ом;  εRн = {sf(f(EPS_U, 2), g(eps_I[e], 3))} = "
  f"{g(eps_Rn[e], 3)};  ΔRн = {g(dRn[e], 2)} Ом  ⇒  Rн = {pm(Rn[e], dRn[e], 'Ом')}")
p(f"Pн = {g(U2[e])}·{g(I[e]*1e3)} = {g(Pn[e]*1e3)} мВт;  εPн = {g(eps_Pn[e], 3)};  "
  f"ΔPн = {g(dPn[e]*1e3, 2)} мВт  ⇒  Pн = {pm(Pn[e]*1e3, dPn[e]*1e3, 'мВт')}")
p(f"Pи = {g(U1[e])}·{g(I[e]*1e3)} = {g(Pi[e]*1e3)} мВт;  εPи = {g(eps_Pi[e], 3)};  "
  f"ΔPи = {g(dPi[e]*1e3, 2)} мВт  ⇒  Pи = {pm(Pi[e]*1e3, dPi[e]*1e3, 'мВт')}")
p(f"η = {g(U2[e])}/{g(U1[e])} = {g(eta[e], 3)};  Δη = {g(eps_eta[0], 3)}·{g(eta[e], 3)} = "
  f"{g(deta[e], 2)}  ⇒  η = {pm(eta[e], deta[e])}")


h("Результаты измерений")
p(f"Обработано точек: n = {n}"
  + (f" (отброшены точки холостого хода, где U1 − U2 < {f(MIN_DU, 2)} В и ток практически "
     f"равен нулю: {n_dropped} шт.)" if n_dropped else "")
  + ((f". Также отброшена точка с Rн = {f(dropped_over[0], 0)} Ом: это больше максимального "
      f"сопротивления реостата Rmax ≈ {f(RN_MAX, 0)} Ом, а показание V2 в ней выбивается из "
      "последовательности соседних измерений. Это сбой (плохой контакт ползунка реостата), а не "
      "сопротивление нагрузки") if len(dropped_over) == 1 else
     (f". Также отброшены точки с Rн = {', '.join(f(x, 0) for x in dropped_over)} Ом: это больше "
      f"максимального сопротивления реостата Rmax ≈ {f(RN_MAX, 0)} Ом, а показания V2 в них "
      "выбиваются из последовательности соседних измерений. Это сбой (плохой контакт ползунка "
      "реостата), а не сопротивление нагрузки") if dropped_over else "")
  + f". Диапазон сопротивления нагрузки: Rн = {f(Rn.min(), 0)} … {f(Rn.max(), 0)} Ом.")
p("Таблица 1. Пять точек из всего диапазона с погрешностями", italic=True, align=C, size=11)
table(["№", "U1 = E, В", "Uн, В", "Iн, мА", "Rн, Ом", "Pн, мВт", "Pи, мВт", "η"],
      [[i + 1, pm_cell(U1[i], dU1[i]), pm_cell(U2[i], dU2[i]), pm_cell(I[i]*1e3, dI[i]*1e3),
        pm_cell(Rn[i], dRn[i]), pm_cell(Pn[i]*1e3, dPn[i]*1e3), pm_cell(Pi[i]*1e3, dPi[i]*1e3),
        pm_cell(eta[i], deta[i])] for i in rows5])
p("Погрешности округлены до одной значащей цифры (до двух, если первая цифра 1 или 2), "
  "значения округлены до того же разряда, что и погрешность. Номер — номер точки после "
  "сортировки по Rн.", size=10)

picture(HERE / "graphs_U_I_eta.png",
        "Рисунок 2. Зависимости Uн(Rн), Iн(Rн), η(Rн); штриховая линия — теория")
picture(HERE / "graphs_P.png",
        "Рисунок 3. Зависимости Pн(Rн) и Pи(Rн); звёздочка — максимум Pн")


h("Максимальная полезная мощность")
p("Теория. Pн = Iн²·Rн = E²·Rн/(Rн + r)². Приравниваем производную к нулю:")
formula("dPн/dRн = E²·[(Rн + r)² − 2Rн(Rн + r)]/(Rн + r)⁴ = E²·(r − Rн)/(Rн + r)³ = 0  ⇒  Rн = r")
formula("Pmax = E²·r/(2r)² = E²/(4r);   η(Rн = r) = r/(r + r) = 0,5")
p(f"E = {pm(E, dE, 'В')}, εE = {pct(dE/E)};  r = {pm(r, dr, 'Ом')}, εr = {pct(eps_r)}")
p(f"Pmax = {g(E)}²/(4·{f(r, 0)}) = {g(P_th*1e3)} мВт;  εPmax = {sf('2·' + pct(dE/E), pct(eps_r))} = "
  f"{pct(eps_P_th)};  ΔPmax = {g(dP_th*1e3, 2)} мВт  ⇒  Pmax(теор) = {pm(P_th*1e3, dP_th*1e3, 'мВт')}")
p(f"Эксперимент. Наибольшая полезная мощность получена в точке № {k+1}: "
  f"Pн = {pm(Pn_m*1e3, dPn_m*1e3, 'мВт')} при Rн = {pm(Rn_m, dRn_m, 'Ом')}, "
  f"КПД η = {pm(eta_m, deta_m)}.")


h("Результаты")
table(["Величина", "Значение", "Интервал"], [
    ["ЭДС E", pm(E, dE, "В"), interval(E, dE, "В")],
    ["Внутреннее сопротивление r", pm(r, dr, "Ом"), interval(r, dr, "Ом")],
    ["Rн при max Pн (эксп.)", pm(Rn_m, dRn_m, "Ом"), interval(Rn_m, dRn_m, "Ом")],
    ["Pн max (эксп.)", pm(Pn_m*1e3, dPn_m*1e3, "мВт"), interval(Pn_m*1e3, dPn_m*1e3, "мВт")],
    ["Pmax = E²/(4r) (теор.)", pm(P_th*1e3, dP_th*1e3, "мВт"), interval(P_th*1e3, dP_th*1e3, "мВт")],
    ["η при max Pн (эксп.)", pm(eta_m, deta_m), interval(eta_m, deta_m)],
    ["η при Rн = r (теор.)", "0,5", "—"],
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
p("1. Вид графиков. Нагрузка и r соединены последовательно, по закону Ома для полной цепи:")
formula("Iн = E/(Rн + r);   Uн = E·Rн/(Rн + r);   η = Rн/(Rн + r);")
formula("Pи = E²/(Rн + r);   Pн = E²·Rн/(Rн + r)²")
p("Ток максимален при Rн = 0 (короткое замыкание, Iкз = E/r) и убывает обратно пропорционально "
  "Rн + r. Напряжение на нагрузке растёт от 0 и стремится к E при Rн → ∞, потому что падение "
  "напряжения на r (Iн·r) уменьшается вместе с током. КПД растёт от 0 и стремится к 1 по той же "
  "причине: η = Uн/E. Полная мощность Pи пропорциональна току и монотонно убывает. Полезная "
  "мощность равна нулю при Rн = 0 (Uн = 0) и стремится к нулю при Rн → ∞ (Iн → 0), поэтому "
  f"между ними у неё есть максимум. Теоретические кривые на рис. 2–3 проходят через кресты "
  f"погрешностей: для Uн(Rн) — у {f(hit_U, 0)} % точек, для Pн(Rн) — у {f(hit_P, 0)} % точек.")
p(f"2. Наибольшая мощность выделяется при Rн = r (вывод выше), при этом η = 0,5: ровно половина "
  f"мощности источника теряется на внутреннем сопротивлении. В работе максимум получен при "
  f"Rн = {pm(Rn_m, dRn_m, 'Ом')}, r = {pm(r, dr, 'Ом')}, КПД в этой точке η = {pm(eta_m, deta_m)}.")
p("3. Наибольший КПД (Rн ≫ r) нужен там, где передаются большие мощности и важны потери энергии: "
  "электростанции и линии электропередачи, питание двигателей, нагревателей, зарядка "
  "аккумуляторов. Наибольшая выделяемая мощность (согласование, Rн = r) нужна в слаботочных "
  "цепях, где энергии мало и важно передать её нагрузке как можно больше, а потери не важны: "
  "антенна и вход радиоприёмника, усилитель и громкоговоритель, линии связи, датчики.")


h("Вывод")
eI_max = eps_I.max()
p(f"1. Получены зависимости Uн(Rн), Iн(Rн), η(Rн), Pн(Rн) и Pи(Rн) в диапазоне "
  f"Rн = {f(Rn.min(), 0)} … {f(Rn.max(), 0)} Ом (число точек n = {n}). С ростом Rн ток уменьшался от "
  f"{g(I.max()*1e3, 3)} до {g(I.min()*1e3, 3)} мА, напряжение на нагрузке росло от {g(U2.min(), 3)} "
  f"до {g(U2.max(), 3)} В. Это соответствует закону Ома для полной цепи Iн = E/(Rн + r): "
  f"теоретическая кривая Uн(Rн) проходит через кресты погрешностей у {f(hit_U, 0)} % точек.")
p(f"2. КПД монотонно рос от {g(eta.min(), 2)} до {g(eta.max(), 2)}, полная мощность источника "
  f"убывала от {g(Pi.max()*1e3, 3)} до {g(Pi.min()*1e3, 3)} мВт, а полезная мощность прошла через "
  f"максимум Pн = {pm(Pn_m*1e3, dPn_m*1e3, 'мВт')} при Rн = {pm(Rn_m, dRn_m, 'Ом')}.")
p(f"3. Теория даёт максимум при Rн = r = {pm(r, dr, 'Ом')} и Pmax = E²/(4r) = "
  f"{pm(P_th*1e3, dP_th*1e3, 'мВт')}. "
  + ("Экспериментальные и теоретические интервалы пересекаются, т.е. результаты совпадают в "
     "пределах погрешности" if (ok_R and ok_P) else
     "Совпадение неполное: " + ", ".join(
         s for s, o in [("положение максимума", ok_R), ("значение Pmax", ok_P)] if not o)
     + " выходит за пределы погрешности (возможные причины: дискретность точек вблизи "
       "максимума, плохой контакт ползунка реостата, отличие r от номинала)")
  + f". КПД в точке максимума мощности η = {pm(eta_m, deta_m)}"
  + (", что согласуется с теоретическим значением 0,5." if ok_eta else
     ", теоретическое значение 0,5 в этот интервал не попадает."))
p(f"4. Погрешности определяются приборной погрешностью датчиков напряжения ({f(EPS_U*100, 0)} %) и "
  f"погрешностью магазина сопротивлений (εr = {pct(eps_r)}); случайная погрешность мала "
  f"(σ(U1) = {g(sE, 2)} В). Относительная погрешность тока растёт с ростом Rн, потому что ток "
  f"находится по малой разности U1 − U2, и достигает {pct(eI_max)} при Rн = "
  f"{f(Rn[np.argmax(eps_I)], 0)} Ом. Поэтому кресты погрешностей на правой части графиков "
  f"больше. Погрешность КПД постоянна по относительной величине: εη = {pct(eps_eta[0])}.")
p("5. Максимум полезной мощности (Rн = r, η = 0,5) и максимум КПД (Rн ≫ r, η → 1, но Pн → 0) "
  "достигаются в разных режимах работы цепи, поэтому режим выбирают в зависимости от назначения "
  "цепи.")

doc.save(OUT_DOCX)
print(f"Отчёт: {OUT_DOCX.name}; графики: graphs_U_I_eta.png, graphs_P.png; таблица: results.csv")
