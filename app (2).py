"""Segel-Analyse (ILCA): FIT-Datei der Garmin-Segelaktivität hochladen und auswerten.

Start:  py -m streamlit run app.py
"""
import io

import fitdecode
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

MS_TO_KN = 1.943844
MIN_KN = 1.5   # ab dieser Geschwindigkeit gilt das Boot als in Fahrt (auch bei wenig Wind auswertbar)
NOGO = 28     # Grad: enger als das zum Wind kann ein Segelboot nicht fahren
SEMI = 180 / 2**31
BUG_COL = {"Backbord": "#d62728", "Steuerbord": "#2ca02c"}
LAB_COL = {"": "#c8c8c8", "Kreuz|Backbord": "#d62728", "Kreuz|Steuerbord": "#2ca02c",
           "Vorwind|": "#ff7f0e"}
BG_COL = {"Kreuz|Backbord": "rgba(214,39,40,0.13)", "Kreuz|Steuerbord": "rgba(44,160,44,0.13)",
          "Vorwind|": "rgba(255,127,14,0.13)"}
MAN_COLS = ["Abschnitt", "Art", "Von", "Nach", "t_mid", "t0", "t1", "Speed_vorher", "Speed_min",
            "Speed_Verlust_kn", "Erholzeit_s", "Distanzverlust_m", "Puls"]


# ----------------------------------------------------------------- Helfer
def angdiff(a, b):
    """Kleinste Winkeldifferenz a-b in Grad (-180..180)."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180


def circ_mean(deg):
    deg = np.asarray(deg, float)
    deg = deg[~np.isnan(deg)]
    if deg.size == 0:
        return np.nan
    r = np.radians(deg)
    return np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = ~np.isnan(x)
    return np.average(x[m], weights=w[m]) if m.any() else np.nan


def runs(v):
    starts = np.r_[0, np.nonzero(v[1:] != v[:-1])[0] + 1]
    return starts, np.r_[starts[1:], len(v)]


# ----------------------------------------------------------------- Daten
@st.cache_data(show_spinner="Lese FIT-Datei ...")
def load_fit(data: bytes) -> pd.DataFrame:
    rows = []
    with fitdecode.FitReader(io.BytesIO(data)) as fit:
        for frame in fit:
            if isinstance(frame, fitdecode.FitDataMessage) and frame.name == "record":
                rows.append({f.name: f.value for f in frame.fields})
    df = pd.DataFrame(rows)
    if df.empty or "position_lat" not in df.columns:
        raise ValueError("Die Datei enthält keine GPS-Daten.")
    return df


def prepare(raw):
    num = lambda c: pd.to_numeric(raw[c], errors="coerce") if c in raw.columns else np.nan
    d = pd.DataFrame({
        "time": pd.to_datetime(raw["timestamp"]),
        "lat": num("position_lat") * SEMI, "lon": num("position_long") * SEMI,
        "speed": (num("enhanced_speed") if "enhanced_speed" in raw.columns else num("speed")) * MS_TO_KN,
        "hr": num("heart_rate"),
    })
    d = d.dropna(subset=["time"]).drop_duplicates("time").set_index("time").sort_index()
    d = d.resample("1s").mean().interpolate(limit=4, limit_area="inside")
    d["t"] = (d.index - d.index[0]).total_seconds()

    x = (d.lon - d.lon.mean()) * np.cos(np.radians(d.lat.mean())) * 111320
    y = (d.lat - d.lat.mean()) * 111320
    xs, ys = (v.rolling(3, center=True, min_periods=1).mean() for v in (x, y))
    dx, dy = xs.shift(-2) - xs.shift(2), ys.shift(-2) - ys.shift(2)
    d["x"], d["y"] = x, y
    r = np.arctan2(dx, dy)
    s = np.sin(r).rolling(3, center=True, min_periods=1).mean()
    c = np.cos(r).rolling(3, center=True, min_periods=1).mean()
    d["hdg"] = np.degrees(np.arctan2(s, c)) % 360
    if d.speed.isna().all():
        d["speed"] = np.hypot(dx, dy) / 4 * MS_TO_KN
    d["speed"] = d.speed.rolling(3, center=True, min_periods=1).mean()
    # "stabil" = Kurs ändert sich innerhalb von 6 s um weniger als 20° (keine Wende/Halse)
    d["steady"] = np.abs(angdiff(d.hdg.shift(-3), d.hdg.shift(3))) < 20
    return d


# ----------------------------------------------------------------- Wind & Kursarten
def _nm(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def _pair_stats(d, w1, a1, b1):
    """Sucht im Kursverlauf die zwei Kurspaare (P: w1 +/- a1, Q: w1+180 +/- b1) als zusammenhängende Schläge und zählt,
    wie oft zwischen den beiden Kursen eines Paares hin und her gedreht wird (Wende/Halse)."""
    h, sp, steady = d.hdg.values, d.speed.values, d.steady.values.astype(bool)
    lab = np.full(len(h), "", dtype=object)
    ok = steady & (sp > MIN_KN) & ~np.isnan(h)
    for name, c, ang in (("P", w1, a1), ("Q", w1 + 180, b1)):
        for sgn in (1, -1):
            lab[ok & (np.abs(angdiff(h, c + sgn * ang)) < 20)] = name + ("+" if sgn > 0 else "-")
    lab = fill_short_gaps(pd.Series(lab), 6).values
    legs = [(lab[s0][0], lab[s0][1], s0, e0 - 1) for s0, e0 in zip(*runs(lab)) if lab[s0] and e0 - s0 >= 8]
    S = {k: dict(dur=0, turns=0, first=None) for k in "PQ"}
    for k, _, i0, i1 in legs:
        S[k]["dur"] += i1 - i0 + 1
        if S[k]["first"] is None:
            S[k]["first"] = i0
    for (k1, s1, i0, i1), (k2, s2, j0, j1) in zip(legs[:-1], legs[1:]):
        if k1 == k2 and s1 != s2 and j0 - i1 <= 30:
            S[k1]["turns"] += 1
    return S


def _orient(d, w1, a1, b1, S):
    """Entscheidet, welches der beiden Kurspaare die Kreuz ist (Paar 1: w1 +/- a1, Paar 2: w1+180 +/- b1).
    Nur Bewegungsrichtung und Wendewinkel, kein Speed:
    1. Gegen den Wind kann kein Boot fahren: in Richtung Wind wird (fast) nie gesegelt, auf dem Gegenkurs schon (Vorwind).
    2. Der Wendewinkel der Kreuz liegt bei ca. 70-110 Grad, enger als ca. 60 Grad ist physikalisch unmöglich.
    3. Auf der Kreuz wird öfter gewendet als auf dem Vorwind gehalst."""
    h, sp, steady = d.hdg.values, d.speed.values, d.steady.values.astype(bool)
    ok = steady & (sp > MIN_KN) & ~np.isnan(h)
    n_ok = max(1, int(ok.sum()))
    o1 = float((ok & (np.abs(angdiff(h, w1)) < NOGO)).sum()) / n_ok
    o2 = float((ok & (np.abs(angdiff(h, w1 + 180)) < NOGO)).sum()) / n_ok
    P, Q = S["P"], S["Q"]
    votes = []
    if o1 + o2 >= 0.02:
        v = float(np.clip((o2 - o1) / 0.03, -1, 1))
        votes.append(("Fahrt direkt in Richtung Wind", 3.0, v,
                      f"in Richtung {w1:.0f}° wurde {100 * o1:.0f} % der Zeit direkt (±{NOGO}°) gefahren, in Richtung {(w1 + 180) % 360:.0f}° {100 * o2:.0f} % "
                      "(gegen den Wind geht es nicht, also liegt der Wind dort, wo kaum direkt gefahren wird)"))
    if P["dur"] and Q["dur"]:
        oa, ob = 2 * a1, 2 * b1
        plaus = lambda x: 70 <= x <= 110
        if plaus(oa) != plaus(ob):
            votes.append(("Wendewinkel passt zur Kreuz", 1.0, 1.0 if plaus(oa) else -1.0,
                          f"Winkel zwischen den Kursen: Paar 1 {oa}°, Paar 2 {ob}° (Kreuz ca. 70-110°)"))
        if abs(oa - ob) >= 10:
            votes.append(("Größerer Wendewinkel", 0.4, float(np.clip((oa - ob) / 20, -1, 1)),
                          f"Paar 1 {oa}°, Paar 2 {ob}° (der Wendewinkel der Kreuz ist meist größer als der der Halse)"))
        qP, qQ = P["turns"] / (P["dur"] / 60), Q["turns"] / (Q["dur"] / 60)
        if qP + qQ > 0:
            votes.append(("Drehungen pro Minute", 0.7, float(np.clip((qP - qQ) / (qP + qQ) / 0.3, -1, 1)),
                          f"{qP:.2f} (Paar 1) gegenüber {qQ:.2f} (Paar 2) (auf der Kreuz wird öfter gewendet)"))
    total = sum(wt * v for _, wt, v, _ in votes)
    p_up = total >= 0
    forced = b1 < 30  # Paar 2 liegt enger als 60 Grad Öffnung: kann keine Kreuz sein
    if forced:
        p_up = True
    w, th = (float(w1), float(a1)) if p_up else (float((w1 + 180) % 360), float(b1))
    nogo = [v for n, wt, v, _ in votes if wt == 3.0]
    conf = "hoch" if forced or (nogo and abs(nogo[0]) >= 0.67) else "mittel" if abs(total) >= 1.0 else "niedrig"
    lines = [f"Gefundene Kurspaare: **Paar 1** um {(w1 - a1) % 360:.0f}° / {(w1 + a1) % 360:.0f}°, "
             f"**Paar 2** um {(w1 + 180 - b1) % 360:.0f}° / {(w1 + 180 + b1) % 360:.0f}°. "
             f"Dazwischen wurde {P['turns']}-mal (Paar 1) bzw. {Q['turns']}-mal (Paar 2) hin und her gedreht."]
    if forced:
        lines.append(f"- Paar 2 öffnet nur {2 * b1}°. Enger als etwa 60° kann kein Boot am Wind segeln, also ist Paar 1 die Kreuz.")
    for name, wt, v, txt in votes:
        lines.append(f"- {name}: {txt} → " + ("spricht für Paar 1 als Kreuz" if v > 0 else "spricht für Paar 2 als Kreuz" if v < 0 else "neutral"))
    lines.append(f"**Ergebnis:** Kreuz = Paar {1 if p_up else 2}, Wind aus {w:.0f}° (Sicherheit: {conf}). "
                 "Bei niedriger Sicherheit den Windpfeil im Track prüfen und ggf. „Auto-Erkennung um 180° drehen“ nutzen.")
    return w, th, dict(text="  \n".join(lines), total=float(total), conf=conf, p_up=bool(p_up))


def estimate_wind(d, hint=None, th0=None):
    """Grobe Windrichtung aus der Kurs-Häufigkeit: Kreuz (Kurse w±35..55°) UND
    Vorwind (Kurse w+180±10..50°) müssen zusammenpassen. Die Richtung (w oder w+180)
    wird so gewählt, dass die Kreuz langsamer ist als der Vorwind."""
    sub = d[(d.speed > MIN_KN) & d.hdg.notna()]
    h, s = sub.hdg.values, sub.speed.values
    counts = np.bincount(np.round(h).astype(int) % 360, minlength=360).astype(float)
    cs = np.convolve(np.r_[counts[-8:], counts, counts[:8]], np.ones(17) / 17, mode="valid")
    ws = np.arange(360)[:, None]
    A, B = np.arange(35, 56)[None, :], np.arange(10, 51)[None, :]
    up = 2 * np.minimum(cs[(ws - A) % 360], cs[(ws + A) % 360])
    dn = 2 * np.minimum(cs[(ws + 180 - B) % 360], cs[(ws + 180 + B) % 360])
    score = up.max(1) + dn.max(1)
    if hint is not None:
        dist = np.abs(angdiff(np.arange(360), hint))
        score = np.where(dist <= 45, score - 0.01 * dist, -1e9)
        return float(np.argmax(score)), float(th0 or 45.0)

    w1 = int(np.argmax(score))
    best = None
    for wc in (w1, (w1 + 90) % 360):  # Achse prüfen; bei zwei gleich breiten Kurspaaren (je ca. 45 Grad) ist die Achse sonst um 90 Grad mehrdeutig
        a, b = int(A[0, up[wc].argmax()]), int(B[0, dn[wc].argmax()])
        S = _pair_stats(d, wc, a, b)
        turns = S["P"]["turns"] + S["Q"]["turns"]  # echte Wenden/Halsen = Hin-und-her-Drehen innerhalb eines Paares
        if best is None or turns > 1.25 * best[0]:
            best = (turns, wc, a, b, S)
    _, wc, a, b, S = best
    w, th, info = _orient(d, wc, a, b, S)
    d.attrs["wind_info"] = info
    return w, th


def course(d, wnd, tu, td):
    """Kursart aus dem Windwinkel (TWA): Kreuz / Halbwind / Vorwind. rel > 0 = Backbord."""
    rel = pd.Series(angdiff(d.hdg, wnd), index=d.index)
    twa = rel.abs()
    kurs = np.where(~(d.speed > MIN_KN) | twa.isna(), "",
                    np.where(twa <= tu, "Kreuz", np.where(twa >= td, "Vorwind", "Halbwind")))
    return pd.Series(kurs, index=d.index), rel


def wind_series(d, up, rel, th, w0, win=60):
    """Gleitende Windrichtung - NUR aus stabilen Kreuzkursen."""
    wi = np.where(up & (rel > 0), d.hdg - th, np.where(up & (rel < 0), d.hdg + th, np.nan))
    r = np.radians(wi)
    S = pd.Series(np.sin(r), index=d.index).rolling(win, center=True, min_periods=10).mean()
    C = pd.Series(np.cos(r), index=d.index).rolling(win, center=True, min_periods=10).mean()
    S = S.interpolate(limit_direction="both").fillna(np.sin(np.radians(w0)))
    C = C.interpolate(limit_direction="both").fillna(np.cos(np.radians(w0)))
    return pd.Series(np.degrees(np.arctan2(S, C)) % 360, index=d.index)


def fill_short_gaps(lab, maxgap=6):
    v = lab.values.copy()
    starts, ends = runs(v)
    for k in range(1, len(starts) - 1):
        if v[starts[k]] == "" and ends[k] - starts[k] <= maxgap and v[starts[k - 1]] == v[starts[k + 1]] != "":
            v[starts[k]:ends[k]] = v[starts[k - 1]]
    return pd.Series(v, index=lab.index)


# ----------------------------------------------------------------- Schläge, Abschnitte, Manöver
def build_legs(d, min_len):
    v = d.seg.values
    rows = []
    for s, e in zip(*runs(v)):
        if v[s] == "":
            continue
        seg = d.iloc[s:e]
        dur = seg.t.iloc[-1] - seg.t.iloc[0] + 1
        if dur < min_len:
            continue
        kurs, bug = v[s].split("|")
        if kurs == "Vorwind":  # Downwind: keine Unterscheidung nach Bug
            bug = ""
        st_ = seg[seg.t >= seg.t.iloc[0] + min(10, 0.3 * dur)]  # Beschleunigung nach Manöver ausblenden
        rows.append(dict(Kurs=kurs, Bug=bug, t0=seg.t.iloc[0], t1=seg.t.iloc[-1], Dauer=dur,
                         Speed=st_.speed.mean(), VMG=st_.vmg.mean(), Puls=st_.hr.mean(),
                         TWA=seg.twa.mean(), Heading=circ_mean(seg.hdg), Wind=circ_mean(seg.wind)))
    legs = pd.DataFrame(rows)
    if legs.empty:
        return legs
    n, prev, names = {"Kreuz": 0, "Vorwind": 0}, None, []
    for _, L in legs.iterrows():
        if prev is None or L.Kurs != prev.Kurs or L.t0 - prev.t1 > 90:
            n[L.Kurs] += 1
        names.append(f"{L.Kurs} {n[L.Kurs]}")
        prev = L
    legs["Abschnitt"] = names
    km = legs.Kurs == "Kreuz"
    legs["Winddrehung"] = np.nan  # + = rechtsdrehend, nur Kreuzschläge
    legs.loc[km, "Winddrehung"] = angdiff(legs.loc[km, "Wind"], legs.loc[km, "Wind"].shift())
    return legs


def flag_legs(legs, thr):
    g = legs.groupby(["Kurs", "Bug"])
    legs["Abw_Speed"] = legs.Speed - g.Speed.transform("mean")
    hdev = legs.Puls - g.Puls.transform("mean")
    sp = pd.Series(np.where(legs.Abw_Speed <= -thr, "⚠ langsam ", np.where(legs.Abw_Speed >= thr, "⬆ schnell ", "")), index=legs.index)
    hr = pd.Series(np.where(hdev >= 8, "♥ Puls hoch", ""), index=legs.index)
    legs["Hinweis"] = (sp + hr).str.strip()
    return legs


def build_maneuvers(d, legs):
    rows = []
    for a, b in zip(legs.index[:-1], legs.index[1:]):
        A, B = legs.loc[a], legs.loc[b]
        if A.Kurs != "Kreuz" or A.Abschnitt != B.Abschnitt or A.Bug == B.Bug or B.t0 - A.t1 > 30:
            continue
        sign = 1  # Fortschritt gegen den Wind
        pre = d[(d.t >= A.t1 - 10) & (d.t <= A.t1 - 2)]
        v_pre, vmg_pre = pre.speed.mean(), sign * pre.vwind.mean() / MS_TO_KN
        t0 = A.t1 - 2
        cand = d[(d.t >= t0) & (d.t <= B.t0 + 10)]
        if cand.speed.isna().all() or np.isnan(v_pre):
            continue
        t_min, v_min = d.loc[cand.speed.idxmin(), "t"], cand.speed.min()
        cap = min(t0 + 45, B.t1)
        after = d[(d.t >= t_min) & (d.t <= cap)]
        rec = after[after.speed >= 0.95 * v_pre]
        t1 = max(rec.t.iloc[0] if len(rec) else cap, B.t0)
        w = d[(d.t >= t0) & (d.t <= t1)]
        loss = vmg_pre * len(w) - sign * w.vwind.sum() / MS_TO_KN
        rows.append(dict(Abschnitt=A.Abschnitt, Art="Wende",
                         Von=A.Bug, Nach=B.Bug, t_mid=(A.t1 + B.t0) / 2, t0=t0, t1=t1,
                         Speed_vorher=v_pre, Speed_min=v_min, Speed_Verlust_kn=v_pre - v_min,
                         Erholzeit_s=t1 - t0, Distanzverlust_m=loss, Puls=pre.hr.mean()))
    mans = pd.DataFrame(rows, columns=MAN_COLS)
    mans["Hinweis"] = ""
    for _, g in mans.groupby("Art"):
        if len(g) >= 4:
            lim = g.Distanzverlust_m.mean() + 1.5 * g.Distanzverlust_m.std()
            mans.loc[g.index[(g.Distanzverlust_m > lim).values], "Hinweis"] = "⚠ hoher Verlust"
    return mans


def relabel(legs, ref):
    """Abschnittsnamen aus der Gesamtanalyse übernehmen (größte zeitliche Überlappung)."""
    names = []
    for _, L in legs.iterrows():
        R = ref[ref.Kurs == L.Kurs]
        if R.empty:
            names.append(L.Abschnitt)
            continue
        ov = np.minimum(R.t1, L.t1) - np.maximum(R.t0, L.t0)
        names.append(R.Abschnitt.iloc[int(np.argmax(ov.values))])
    return names


def analyze(d, hint, flip, min_len, tu, td, thr, th0=None, ref_legs=None):
    d = d.copy()
    w, th = estimate_wind(d, hint, th0)
    if flip and hint is None:
        w = (w + 180) % 360
    for _ in range(2):  # Wind und Wendewinkel aus den Kreuzkursen nachschärfen
        kurs, rel = course(d, w, tu, td)
        up = (kurs == "Kreuz") & d.steady
        hP, hS = circ_mean(d.hdg[up & (rel > 0)]), circ_mean(d.hdg[up & (rel < 0)])
        if not (np.isnan(hP) or np.isnan(hS)):
            dd = float(angdiff(hP, hS))
            if dd > 0:
                th, w = dd / 2, (hS + dd / 2) % 360
        elif not np.isnan(hP):  # nur ein Bug im Zeitraum: Wendewinkel bleibt, Wind daraus ableiten
            w = (hP - th) % 360
        elif not np.isnan(hS):
            w = (hS + th) % 360
    kurs, rel = course(d, w, tu, td)
    d["wind"] = wind_series(d, (kurs == "Kreuz") & d.steady, rel, th, w)
    kurs, rel = course(d, d.wind, tu, td)
    d["kurs"], d["rel"], d["twa"] = kurs, rel, rel.abs()
    mv = d.steady.values.astype(bool) & (d.speed.values > MIN_KN) & d.twa.notna().values
    d.attrs["wind_check"] = float(((d.twa.values < NOGO) & mv).sum() / max(1, mv.sum()))
    d["bug"] = np.where(rel > 0, "Backbord", "Steuerbord")
    ok = d.steady & kurs.isin(["Kreuz", "Vorwind"])
    seg_lab = np.where(ok, np.where(kurs == "Kreuz", "Kreuz|" + d.bug, "Vorwind|"), "")
    d["seg"] = fill_short_gaps(pd.Series(seg_lab, index=d.index))
    d["vwind"] = d.speed * np.cos(np.radians(d.rel))  # + = Fortschritt gegen den Wind
    d["vmg"] = np.where(kurs == "Kreuz", d.vwind, np.where(kurs == "Vorwind", -d.vwind, np.nan))
    legs = build_legs(d, min_len)
    d["lab"] = ""
    if legs.empty:
        return d, legs, pd.DataFrame(columns=MAN_COLS), w, th
    if ref_legs is not None:
        legs["Abschnitt"] = relabel(legs, ref_legs)
    for _, L in legs.iterrows():
        d.loc[(d.t >= L.t0) & (d.t <= L.t1), "lab"] = f"{L.Kurs}|{L.Bug}"
    legs = flag_legs(legs, thr)
    return d, legs, build_maneuvers(d, legs), w, th


def summarize_by(legs, keys):
    rows = []
    for key, g in legs.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        n = len(g)
        rows.append({**dict(zip(keys, key)), "Schläge": n, "Zeit_s": g.Dauer.sum(),
                     "Speed_kn": wmean(g.Speed, g.Dauer),
                     "Speed_SE": g.Speed.std() / np.sqrt(n) if n > 1 else np.nan,
                     "VMG_kn": wmean(g.VMG, g.Dauer), "Puls": wmean(g.Puls, g.Dauer)})
    return pd.DataFrame(rows)


def leg_points(d, legs, kurs):
    parts = []
    for _, L in legs[legs.Kurs == kurs].iterrows():
        seg = d[(d.t >= L.t0 + min(10, 0.3 * L.Dauer)) & (d.t <= L.t1)].copy()
        seg["Abschnitt"], seg["Bug"] = L.Abschnitt, L.Bug
        parts.append(seg)
    if not parts:
        return pd.DataFrame()
    dw = pd.concat(parts)
    return dw[dw.twa.notna()]


TICK = "%-H:%-M:%-S"


def hms(sec):
    """Sekunden -> h:m:s (z. B. 0:0:14)."""
    sec = int(round(float(sec)))
    return f"{sec // 3600}:{sec % 3600 // 60}:{sec % 60}"


def ts(sec):
    return pd.Timestamp(float(sec), unit="s")


def tdt(sec):
    return pd.to_datetime(np.asarray(sec, float), unit="s")


def gaps(t, y, thr=6):
    """Zeit (s) -> Datumsachse; NaN einfügen, wo Zeitlücken liegen, damit Linien nicht über nicht gewählte Bereiche verbunden werden."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    i = np.nonzero(np.diff(t) > thr)[0] + 1
    return tdt(np.insert(t, i, np.nan)), np.insert(y, i, np.nan)


def section_table(legs, mans, thr):
    rows = []
    for ab, g in legs.groupby("Abschnitt", sort=False):
        P, S = g[g.Bug == "Backbord"], g[g.Bug == "Steuerbord"]
        mm = mans[mans.Abschnitt == ab]
        rows.append({"Abschnitt": ab, "Kurs": g.Kurs.iloc[0], "Start": hms(g.t0.min()),
                     "Dauer": hms(g.Dauer.sum()), "Schläge": len(g),
                     "Backbord Speed": wmean(P.Speed, P.Dauer), "Steuerbord Speed": wmean(S.Speed, S.Dauer),
                     "Ø Windwinkel (°)": wmean(g.TWA, g.Dauer),
                     "Ø Speed": wmean(g.Speed, g.Dauer), "Ø VMG": wmean(g.VMG, g.Dauer),
                     "Puls Backbord": wmean(P.Puls, P.Dauer), "Puls Steuerbord": wmean(S.Puls, S.Dauer),
                     "Ø Puls": wmean(g.Puls, g.Dauer), "Manöver": len(mm) if g.Kurs.iloc[0] == "Kreuz" else np.nan,
                     "Ø Distanzverlust (m)": mm.Distanzverlust_m.mean() if len(mm) else np.nan})
    sec = pd.DataFrame(rows)
    sec["Abw. zu übrigen (kn)"], sec["Hinweis"] = np.nan, ""
    for _, g in sec.groupby("Kurs"):
        if len(g) < 2:
            continue
        for i in g.index:
            dev = sec.at[i, "Ø Speed"] - g.drop(i)["Ø Speed"].mean()
            sec.at[i, "Abw. zu übrigen (kn)"] = dev
            sec.at[i, "Hinweis"] = "⚠ langsamer" if dev <= -thr else ("⬆ schneller" if dev >= thr else "")
    return sec


def highlight(row):
    h = str(row.get("Hinweis", ""))
    col = "background-color: #ffd6d6" if ("langsam" in h or "hoher" in h) else ("background-color: #d6f5d6" if "schnell" in h else "")
    return [col] * len(row)


def show(df):
    st.dataframe(df.style.apply(highlight, axis=1).format(precision=2, na_rep="–"))


def maneuver_overlay(d, mans, art):
    fig = go.Figure()
    prof = []
    for _, t in mans.iterrows():
        seg = d[(d.t >= t.t_mid - 15) & (d.t <= t.t_mid + 35)]
        rt = (seg.t - t.t_mid).round()
        fig.add_trace(go.Scatter(x=rt, y=seg.speed, mode="lines", line=dict(color="lightgray", width=1),
                                 showlegend=False, hoverinfo="skip"))
        prof.append(pd.DataFrame({"rt": rt.values, "speed": seg.speed.values, "Von": t.Von}))
    prof = pd.concat(prof)
    for von, g in prof.groupby("Von"):
        mean = g.groupby("rt").speed.mean()
        fig.add_trace(go.Scatter(x=mean.index, y=mean.values, name=f"Ø {art} von {von}",
                                 line=dict(color=BUG_COL[von], width=3)))
    fig.update_layout(title=f"Speedverlauf um die {art} (0 s = Mitte)", xaxis_title="Sekunden",
                      yaxis_title="Knoten", height=400)
    return fig


# ----------------------------------------------------------------- UI
# ----------------------------------------------------------------- PDF-Export (max. 2 Seiten, nur der betrachtete Zeitraum)
PW, PH, LM, CW = 8.27, 11.69, 0.55, 7.17  # A4 hoch, Maße in Zoll


def _f(v, nd=2):
    return "–" if pd.isna(v) else f"{v:.{nd}f}".replace(".", ",")


def _ax(fig, y, h, x=LM, w=CW):
    return fig.add_axes([x / PW, 1 - (y + h) / PH, w / PW, h / PH])


def _text(fig, y, s, size=8.5, bold=False, color="black", italic=False, x=LM):
    fig.text(x / PW, 1 - y / PH, s, fontsize=size, fontweight="bold" if bold else "normal", color=color,
             va="top", style="italic" if italic else "normal")


def _table(fig, y, header, rows, widths, flags=None, maxrows=14):
    """Tabelle zeichnen, Rückgabe: neue y-Position."""
    if not rows:
        _text(fig, y, "Keine Daten im gewählten Zeitraum.", 8, italic=True)
        return y + 0.35
    extra = len(rows) - maxrows
    rows, flags = rows[:maxrows], (flags or [""] * len(rows))[:maxrows]
    h = 0.2 * (len(rows) + 1)
    ax = _ax(fig, y, h)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, colWidths=[x / sum(widths) for x in widths],
                 cellLoc="center", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(6.8)
    for (r, c), cell in t.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#e8ecf3")
            cell.get_text().set_fontweight("bold")
        elif flags[r - 1] == "bad":
            cell.set_facecolor("#ffd9d9")
        elif flags[r - 1] == "good":
            cell.set_facecolor("#d8f3dc")
    y += h
    if extra > 0:
        _text(fig, y + 0.03, f"… {extra} weitere Zeilen im Tool", 6.5, color="#666666")
        y += 0.18
    return y + 0.15


def _slots(fig, y, h=2.9):
    """Zwei Diagramm-Felder nebeneinander."""
    return [_ax(fig, y + 0.3, h - 0.8, x=LM + 0.5 + i * 3.6, w=2.65) for i in (0, 1)], y + h


def _style(ax, title, xl, yl):
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(xl, fontsize=7)
    ax.set_ylabel(yl, fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)


def _empty(ax, title, msg="zu wenige Daten"):
    ax.set_title(title, fontsize=8.5)
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=8, color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])


def _twa_speed(ax, pts, step, title, by_bug, vline=None):
    if pts.empty:
        return _empty(ax, title)
    pts = pts.assign(b=pts.twa // step * step + step / 2)
    groups = list(pts.groupby("Bug")) if by_bug else [(None, pts)]
    plotted = False
    for bug, g in groups:
        b = g.groupby("b").speed.agg(["mean", "size"])
        b = b[b["size"] >= 10]
        if not b.empty:
            ax.plot(b.index, b["mean"], marker="o", ms=3, lw=1.2, color=BUG_COL.get(bug, "#1f77b4"), label=bug)
            plotted = True
    if not plotted:
        return _empty(ax, title)
    if vline:
        ax.axvline(vline, ls=":", color="#555555", lw=1)
    if by_bug:
        ax.legend(fontsize=6.5)
    _style(ax, title, "Windwinkel (°)", "Speed (kn)")


def _pulse_speed(ax, kr):
    k = kr[kr.Puls.notna()]
    if k.empty:
        return _empty(ax, "Puls vs. Speed je Kreuzschlag", "keine Pulsdaten")
    for bug, col in BUG_COL.items():
        g = k[k.Bug == bug]
        if not g.empty:
            ax.scatter(g.Speed, g.Puls, s=8 + 3 * np.sqrt(g.Dauer), color=col, alpha=0.7, label=bug)
    ax.legend(fontsize=6.5)
    _style(ax, "Puls vs. Speed je Kreuzschlag", "Speed (kn)", "Puls (bpm)")


def _man_overlay(ax, d, mans):
    if mans.empty:
        return _empty(ax, "Speed um die Wende", "keine Wenden")
    prof = []
    for _, t in mans.iterrows():
        seg = d[(d.t >= t.t_mid - 15) & (d.t <= t.t_mid + 35)]
        rt = (seg.t - t.t_mid).round()
        ax.plot(rt, seg.speed, color="#cccccc", lw=0.6)
        prof.append(pd.DataFrame({"rt": rt.values, "speed": seg.speed.values, "Von": t.Von}))
    for von, g in pd.concat(prof).groupby("Von"):
        m = g.groupby("rt").speed.mean()
        ax.plot(m.index, m.values, color=BUG_COL.get(von, "#333333"), lw=2, label=f"Ø Wende von {von}")
    ax.legend(fontsize=6.5)
    _style(ax, "Wenden: Speed um die Wende (0 s = Mitte)", "Sekunden", "Speed (kn)")


def downwind_rows(d, legs, deep):
    dw = leg_points(d, legs, "Vorwind")
    if dw.empty:
        return [], dw
    dw["tief"] = dw.twa >= deep
    rows = []
    for ab, g in dw.groupby("Abschnitt", sort=False):
        ls = legs[legs.Abschnitt == ab]
        t, o = g[g.tief], g[~g.tief]
        dv = t.vmg.mean() - o.vmg.mean() if len(t) >= 15 and len(o) >= 15 else np.nan
        rows.append([ab, hms(ls.t0.min()), hms(ls.Dauer.sum()), _f(g.twa.mean(), 0) + "°", _f(100 * g.tief.mean(), 0) + " %",
                     _f(g.speed.mean()), _f(g.vmg.mean()), _f(g.hr.mean(), 0), _f(dv)])
    return rows, dw


def build_pdf(d, legs, mans, w, th, scope, date_txt, thr, deep):
    buf = io.BytesIO()
    kr = legs[legs.Kurs == "Kreuz"]
    n_dw = legs[legs.Kurs == "Vorwind"].Abschnitt.nunique()
    with PdfPages(buf) as pdf:
        pdf.infodict()["Title"] = "Segel-Analyse"
        # ---------------- Seite 1: Kreuz
        fig = plt.figure(figsize=(PW, PH))
        _text(fig, 0.45, "Segel-Analyse", 16, bold=True)
        _text(fig, 0.85, f"Auswertung: {scope}", 9)
        _text(fig, 1.05, f"Aufzeichnung ab {date_txt}  |  Wind {w:.0f}°  |  Wendewinkel {2 * th:.0f}°  |  "
                         f"Kreuzschläge {len(kr)}  |  Downwind-Abschnitte {n_dw}  |  Wenden {len(mans)}", 7.5, color="#444444")
        y = 1.5
        _text(fig, y, "Kreuz: Ø Speed und Puls je Kreuz", 10.5, bold=True)
        y += 0.3
        if kr.empty:
            _text(fig, y, "Keine Kreuzschläge im gewählten Zeitraum.", 8, italic=True)
            y += 0.4
        else:
            sec = section_table(kr, mans, thr)
            rows, flags = [], []
            for _, r in sec.iterrows():
                h = r["Hinweis"]
                flags.append("bad" if "langsamer" in h else "good" if "schneller" in h else "")
                rows.append([r["Abschnitt"], r["Start"], r["Dauer"], str(r["Schläge"]), _f(r["Backbord Speed"]),
                             _f(r["Steuerbord Speed"]), _f(r["Ø Speed"]), _f(r["Ø VMG"]), _f(r["Puls Backbord"], 0),
                             _f(r["Puls Steuerbord"], 0), _f(r["Ø Puls"], 0), _f(r["Abw. zu übrigen (kn)"]),
                             h.replace("⚠ ", "").replace("⬆ ", "")])
            y = _table(fig, y, ["Kreuz", "Start", "Dauer", "Schläge", "Speed B", "Speed S", "Ø Speed", "Ø VMG", "Puls B",
                                "Puls S", "Ø Puls", "Abw. kn", "Hinweis"], rows,
                       [1.5, 1, 1, 0.9, 1, 1, 1, 1, 0.9, 0.9, 0.9, 0.9, 1.3], flags)
            _text(fig, y - 0.1, "B = Backbord, S = Steuerbord (Wind von …). Rot/grün = deutlich langsamer/schneller als die übrigen Kreuze "
                                f"(Schwelle {thr:.2f} kn).".replace(".", ","), 6.5, color="#666666")
            y += 0.2
            (a1, a2), y = _slots(fig, y)
            _pulse_speed(a1, kr)
            _twa_speed(a2, leg_points(d, legs, "Kreuz"), 2, "Kreuz: Speed nach Windwinkel", True)
        _text(fig, PH - 0.3, "Segel-Analyse · Seite 1/2", 6.5, color="#888888", x=PW / 2 - 0.5)
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- Seite 2: Downwind und Wenden
        fig = plt.figure(figsize=(PW, PH))
        y = 0.5
        _text(fig, y, "Downwind (nur Windwinkel, keine Baumseite)", 10.5, bold=True)
        y += 0.3
        rows, dw = downwind_rows(d, legs, deep)
        y = _table(fig, y, ["Downwind", "Start", "Dauer", "Ø Windwinkel", f"Anteil tief (≥{deep}°)", "Ø Speed", "Ø VMG", "Ø Puls",
                            "VMG tief vs. normal"], rows, [1.5, 1, 1, 1.2, 1.5, 1, 1, 1, 1.5], maxrows=8)
        (a1, a2), y = _slots(fig, y)
        _twa_speed(a1, dw, 5, "Downwind: Speed nach Windwinkel", False, vline=deep)
        _man_overlay(a2, d, mans)

        _text(fig, y, "Wenden (Kreuz)", 10.5, bold=True)
        y += 0.3
        if mans.empty:
            _text(fig, y, "Keine Wenden im gewählten Zeitraum.", 8, italic=True)
        else:
            kpi = (f"{len(mans)} Wenden  |  Ø Speedverlust {_f(mans.Speed_Verlust_kn.mean())} kn  |  Ø Erholzeit {hms(mans.Erholzeit_s.mean())}"
                   f"  |  Ø Distanzverlust {_f(mans.Distanzverlust_m.mean(), 1)} m")
            by = mans.groupby("Von").Distanzverlust_m.mean()
            if len(by):
                kpi += "  |  Distanzverlust je Bug: " + ", ".join(f"von {k} {_f(v, 1)} m" for k, v in by.items())
            _text(fig, y, kpi, 7.2)
            y += 0.3
            if len(mans) <= 14:
                rows = [[m.Abschnitt, m.Von, _f(m.Speed_vorher), _f(m.Speed_min), _f(m.Speed_Verlust_kn), hms(m.Erholzeit_s),
                         _f(m.Distanzverlust_m, 1), _f(m.Puls, 0), (m.Hinweis or "").replace("⚠ ", "")] for _, m in mans.iterrows()]
                y = _table(fig, y, ["Kreuz", "Von", "Speed vorher", "Speed min", "Verlust kn", "Erholzeit", "Distanzverl. m", "Puls", "Hinweis"],
                           rows, [1.5, 1.2, 1.1, 1.1, 1, 1, 1.2, 0.8, 1.5], ["bad" if r[-1] else "" for r in rows])
            else:
                rows = []
                for ab, g in mans.groupby("Abschnitt", sort=False):
                    rows.append([ab, str(len(g)), _f(g.Speed_Verlust_kn.mean()), hms(g.Erholzeit_s.mean()),
                                 _f(g.Distanzverlust_m.mean(), 1), str(int((g.Hinweis != "").sum()))])
                y = _table(fig, y, ["Kreuz", "Wenden", "Ø Speedverlust kn", "Ø Erholzeit", "Ø Distanzverlust m", "Ausreißer"],
                           rows, [1.5, 1, 1.5, 1.2, 1.5, 1], maxrows=10)
                fl = mans[mans.Hinweis != ""]
                _text(fig, y, f"Ausreißer-Wenden (bei {len(mans)} Wenden: Zusammenfassung je Kreuz plus Ausreißer)", 8.5, bold=True)
                y += 0.25
                rows = [[m.Abschnitt, m.Von, _f(m.Speed_vorher), _f(m.Speed_min), _f(m.Speed_Verlust_kn), hms(m.Erholzeit_s),
                         _f(m.Distanzverlust_m, 1)] for _, m in fl.iterrows()]
                y = _table(fig, y, ["Kreuz", "Von", "Speed vorher", "Speed min", "Verlust kn", "Erholzeit", "Distanzverl. m"],
                           rows, [1.5, 1.2, 1.1, 1.1, 1, 1, 1.2], ["bad"] * len(rows), maxrows=6)
        _text(fig, PH - 0.3, "Segel-Analyse · Seite 2/2", 6.5, color="#888888", x=PW / 2 - 0.5)
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


ANALYSIS_VERSION = "v9-ohne-speed"  # bei Änderungen an der Analyse hochzählen (leert den Zwischenspeicher)


@st.cache_data(show_spinner="Lese und bereite Daten auf ...")
def load_prepared(data: bytes):
    return prepare(load_fit(data))


@st.cache_data(show_spinner="Analysiere die Einheit ...")
def full_analysis(data, hint, flip, min_len, twa_up, twa_dn, thr, ver):
    return analyze(load_prepared(data), hint, flip, min_len, twa_up, twa_dn, thr)


@st.cache_data(show_spinner="Berechne die Auswahl ...")
def window_analysis(data, ivs, hint, flip, min_len, twa_up, twa_dn, thr, ver):
    """Jeden gewählten Zeitraum einzeln (mit eigenem Wind) auswerten und zusammenführen."""
    d0 = load_prepared(data)
    _, legs_f, _, w_f, th_f = full_analysis(data, hint, flip, min_len, twa_up, twa_dn, thr, ver)
    parts = [analyze(d0[(d0.t >= a) & (d0.t <= b)], w_f, False, min_len, twa_up, twa_dn, thr, th_f, legs_f)
             for a, b in ivs]
    good = [p for p in parts if not p[1].empty]
    if not good:
        return None
    d = pd.concat([p[0] for p in parts])
    legs = flag_legs(pd.concat([p[1] for p in good], ignore_index=True), thr)
    mans = pd.concat([p[2] for p in good], ignore_index=True)
    mans["Hinweis"] = ""
    if len(mans) >= 4:
        lim = mans.Distanzverlust_m.mean() + 1.5 * mans.Distanzverlust_m.std()
        mans.loc[(mans.Distanzverlust_m > lim).values, "Hinweis"] = "⚠ hoher Verlust"
    return d, legs, mans, circ_mean([p[3] for p in good]), float(np.mean([p[4] for p in good]))


def section_points(d_f, legs_f):
    """Punkte (jeder 3.) je Abschnitt für die Kartenauswahl."""
    t = d_f.t.values
    out = {}
    for ab, g in legs_f.groupby("Abschnitt", sort=False):
        idx = np.concatenate([np.arange(np.searchsorted(t, L.t0), np.searchsorted(t, L.t1, side="right"))
                              for _, L in g.iterrows()])
        if len(idx):
            out[ab] = (d_f.x.values[idx][::3], d_f.y.values[idx][::3])
    return out


st.set_page_config(page_title="Segel-Analyse", layout="wide")
st.title("⛵ Segel-Analyse")

# Feste Einstellungen (für Benutzer nicht veränderbar)
min_len = 5      # Mindestlänge eines Schlags (s)
thr = 0.20       # Ausreißer-Schwelle (kn)
twa_up = 60      # Kreuz bis Windwinkel (°)
twa_dn = 135     # Downwind ab Windwinkel (°)
deep = 170       # tiefer Kurs ab Windwinkel (°)

with st.sidebar:
    st.header("Einstellungen")
    use_hint = st.checkbox("Windrichtung manuell vorgeben")
    hint = st.slider("Wind kommt aus (°)", 0, 359, 270) if use_hint else None
    flip = st.checkbox("Auto-Erkennung um 180° drehen", disabled=use_hint,
                       help="Falls Kreuz und Vorwind vertauscht erkannt wurden.")

up_file = st.file_uploader("FIT-Datei der Segelaktivität", type=["fit"])
if not up_file:
    st.info("Lade eine .fit-Datei hoch (Garmin Connect → Aktivität → Zahnrad → „Originaldatei exportieren“).")
    st.stop()

# ---------------------------------------------------------- Gesamtanalyse (zwischengespeichert)
data = up_file.getvalue()
try:
    d_f, legs_f, mans_f, w_f, th_f = full_analysis(data, hint, flip, min_len, twa_up, twa_dn, thr, ANALYSIS_VERSION)
except Exception as e:
    st.error(f"Auswertung fehlgeschlagen: {e}")
    st.stop()
if legs_f.empty:
    st.warning("Keine Schläge erkannt. Gib die Windrichtung vor oder drehe die Auto-Erkennung um 180°.")
    st.stop()

# ---------------------------------------------------------- Zeitraum (gilt für alle Reiter)
sig = f"{up_file.name}_{up_file.size}"
tmax_s = int(d_f.t.max())
wkey, tkey, dkey, nkey, pkey = (f"win_{sig}", f"selmode_{sig}", f"draft_{sig}", f"mapcnt_{sig}", f"pending_{sig}")
secs = legs_f.groupby("Abschnitt", sort=False).agg(t0=("t0", "min"), t1=("t1", "max"), Kurs=("Kurs", "first"))
ckeys = {ab: f"chk_{sig}_{ab}" for ab in secs.index}

# Auswahl von der Karte übernehmen (muss vor dem Anlegen der Häkchen passieren)
_pend = st.session_state.pop(pkey, None)
if _pend is not None:
    for ab, k in ckeys.items():
        st.session_state[k] = ab in _pend

# Punkte der Abschnitte für die Kartenauswahl einmalig berechnen
sp_key = f"secpts_{sig}_{hint}_{flip}_{ANALYSIS_VERSION}"
if sp_key not in st.session_state:
    st.session_state[sp_key] = section_points(d_f, legs_f)
sp = st.session_state[sp_key]


def clear_sel():
    for k in ckeys.values():
        st.session_state[k] = False


st.subheader("Zeitraum")
with st.expander("Schnellwahl: Abschnitte ankreuzen (Mehrfachauswahl möglich)"):
    cA, cB = st.columns(2)
    for ab in secs.index:
        r = secs.loc[ab]
        (cA if r.Kurs == "Kreuz" else cB).checkbox(f"{ab} (ab {hms(r.t0)}; Dauer {hms(r.t1 - r.t0)})", key=ckeys[ab])
    st.button("Auswahl zurücksetzen", on_click=clear_sel)
chosen = [ab for ab in secs.index if st.session_state.get(ckeys[ab], False)]

tl_box = st.container()
opts_t = sorted(set(range(0, tmax_s + 1, 2)) | {tmax_s})
win = st.select_slider("Zeitfenster - gilt für alle Reiter", options=opts_t, value=(0, tmax_s), format_func=hms,
                       key=wkey, disabled=bool(chosen))
if chosen:
    ivs = sorted((max(0, secs.loc[ab, "t0"] - 5), min(tmax_s, secs.loc[ab, "t1"] + 5)) for ab in chosen)
    sel_iv = []
    for a_, b_ in ivs:  # überlappende Bereiche zusammenfassen
        if sel_iv and a_ <= sel_iv[-1][1]:
            sel_iv[-1] = (sel_iv[-1][0], max(sel_iv[-1][1], b_))
        else:
            sel_iv.append((a_, b_))
else:
    sel_iv = [win]

fig = go.Figure()
for ab, r in secs.iterrows():
    fig.add_shape(type="rect", x0=ts(r.t0), x1=ts(r.t1), y0=0, y1=1, line_width=0,
                  fillcolor="rgba(31,119,180,0.35)" if r.Kurs == "Kreuz" else "rgba(255,127,14,0.35)")
    fig.add_annotation(x=ts((r.t0 + r.t1) / 2), y=0.5, text=f"{ab}<br>ab {hms(r.t0)}", showarrow=False, font=dict(size=10))
edges = [0] + [x for iv in sel_iv for x in iv] + [tmax_s]
for i in range(0, len(edges) - 1, 2):
    if edges[i + 1] > edges[i]:
        fig.add_shape(type="rect", x0=ts(edges[i]), x1=ts(edges[i + 1]), y0=0, y1=1, line_width=0,
                      fillcolor="rgba(255,255,255,0.8)")
fig.update_xaxes(type="date", range=[ts(0), ts(tmax_s)], tickformat=TICK, hoverformat=TICK, fixedrange=True)
fig.update_yaxes(visible=False, range=[0, 1], fixedrange=True)
fig.update_layout(height=125, margin=dict(l=10, r=10, t=5, b=40))
with tl_box:
    st.plotly_chart(fig, config=dict(displayModeBar=False))
    st.caption("Blau = Kreuz, orange = Downwind (mit Startzeit h:m:s). Abgeblendet = außerhalb des gewählten Zeitraums."
               + (" Abschnittsauswahl aktiv, der Regler ist deaktiviert (Auswahl zurücksetzen, um ihn wieder zu nutzen)." if chosen else ""))

# ---------------------------------------------------------- Analyse für den gewählten Zeitraum (zwischengespeichert)
if not chosen and win[0] <= 2 and win[1] >= tmax_s - 2:
    d, legs, mans, w, th = d_f, legs_f, mans_f, w_f, th_f
else:
    try:
        res = window_analysis(data, tuple(sel_iv), hint, flip, min_len, twa_up, twa_dn, thr, ANALYSIS_VERSION)
    except Exception as e:
        st.error(f"Auswertung des Zeitraums fehlgeschlagen: {e}")
        st.stop()
    if res is None:
        st.warning("Im gewählten Zeitraum wurden keine Schläge erkannt. Wähle einen größeren Zeitraum.")
        st.stop()
    d, legs, mans, w, th = res
    what = ", ".join(chosen) if chosen else f"{hms(win[0])} bis {hms(win[1])}"
    st.info(f"Alle Auswertungen beziehen sich nur auf: {what}. Windrichtung, Wendewinkel, Windverlauf, VMG und Windwinkel "
            f"wurden allein aus diesem Zeitraum neu berechnet (jeweils je zusammenhängendem Zeitraum; Gesamteinheit: Wind {w_f:.0f}°).")

c = st.columns(5)
c[0].metric("Windrichtung (Ø im Zeitraum)", f"{w:.0f}°")
c[1].metric("Wendewinkel (Kreuz)", f"{2 * th:.0f}°")
c[2].metric("Kreuzschläge", int((legs.Kurs == "Kreuz").sum()))
c[3].metric("Downwind-Schläge", int((legs.Kurs == "Vorwind").sum()))
c[4].metric("Wenden (Kreuz)", len(mans))
st.caption("Wind und Bug sind aus deinen Kursen geschätzt. Der Windpfeil im Track muss in Richtung Kreuz zeigen. "
           "Sonst „Auto-Erkennung um 180° drehen“ oder die Windrichtung manuell setzen.")

_chk = d_f.attrs.get("wind_check", 0.0)
if _chk > 0.10:
    st.warning(f"Achtung: In {100 * _chk:.0f} % der ruhigen Fahrt zeigt der Kurs enger als {NOGO}° gegen den Wind. Das kann kein Segelboot, "
               "die Windrichtung ist daher sehr wahrscheinlich um 180° vertauscht. Prüfe den Windpfeil im Track und aktiviere ggf. "
               "links „Auto-Erkennung um 180° drehen“.")
_wi = d_f.attrs.get("wind_info")
if _wi:
    with st.expander("Wie wurde die Windrichtung bestimmt? (Gesamteinheit)"):
        st.markdown(_wi["text"])

if chosen:
    scope_label = ", ".join(chosen)
elif win[0] <= 2 and win[1] >= tmax_s - 2:
    scope_label = "Gesamte Einheit"
else:
    scope_label = f"Zeitfenster {hms(win[0])} bis {hms(win[1])}"
scope_label = scope_label[:140]
date_txt = d_f.index[0].strftime("%d.%m.%Y %H:%M") + " UTC"


@st.fragment  # Fragment: PDF erstellen lädt nicht die ganze Auswertung neu
def pdf_export():
    skey = f"pdf_{sig}"
    ident = (scope_label, hint, flip)
    cA, cB = st.columns([1, 3])
    if cA.button("📄 PDF erstellen", key=f"mkpdf_{sig}", help="2-seitige Zusammenfassung des aktuell betrachteten Zeitraums"):
        try:
            with st.spinner("Erstelle PDF ..."):
                st.session_state[skey] = (ident, build_pdf(d, legs, mans, w, th, scope_label, date_txt, thr, deep))
        except Exception as e:
            st.error(f"PDF konnte nicht erstellt werden: {e}")
    stored = st.session_state.get(skey)
    if stored and stored[0] == ident:
        cB.download_button("⬇️ PDF herunterladen", stored[1], file_name=up_file.name.rsplit(".", 1)[0] + "_analyse.pdf",
                           mime="application/pdf", key=f"dlpdf_{sig}")


pdf_export()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Übersicht", "Wind", "Kreuze", "Wenden", "Downwind"])

# ---------------------------------------------------------- Übersicht
with tab1:
    def track_fig(height, clickable=False, pan=False):
        """Track mit erkannten Kursen. clickable: unsichtbare Klickfläche, damit ein Klick auf den Track das Kartenfenster öffnet."""
        fig = go.Figure()
        for lab, col in LAB_COL.items():
            outside = (d_f.lab == lab) & ~d_f.index.isin(d.index)  # außerhalb des Zeitraums: milchig
            if outside.any():
                fig.add_trace(go.Scattergl(x=d_f.x[outside], y=d_f.y[outside], mode="markers", showlegend=False,
                                           marker=dict(size=3, color=col, opacity=0.1), hoverinfo="skip",
                                           selected=dict(marker=dict(opacity=0.1)), unselected=dict(marker=dict(opacity=0.1))))
            sel = d.lab == lab
            fig.add_trace(go.Scattergl(x=d.x[sel], y=d.y[sel], mode="markers", marker=dict(size=3, color=col),
                                       name=lab.replace("|", " ").strip() if lab else "Manöver / Halbwind",
                                       selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1))))
        if clickable:
            fig.add_trace(go.Scatter(x=d.x.values[::4], y=d.y.values[::4], mode="markers", showlegend=False, hoverinfo="none",
                                     marker=dict(size=14, opacity=0), selected=dict(marker=dict(opacity=0)),
                                     unselected=dict(marker=dict(opacity=0))))
        cx, cy = (d.x.min() + d.x.max()) / 2, (d.y.min() + d.y.max()) / 2
        L = 0.3 * max(d.x.max() - d.x.min(), d.y.max() - d.y.min())
        fig.add_annotation(x=cx, y=cy, ax=cx + L * np.sin(np.radians(w)), ay=cy + L * np.cos(np.radians(w)),
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=3,
                           text=f"Wind {w:.0f}°", font=dict(size=14))
        fig.update_yaxes(scaleanchor="x")
        fig.update_layout(title="Track mit erkannten Kursen (außerhalb des Zeitraums abgeblendet)", height=height,
                          clickmode="event+select" if clickable else "event", dragmode="pan" if pan else "zoom")
        return fig

    @st.dialog("🗺️ Karte", width="large")
    def map_dialog():
        st.plotly_chart(track_fig(680, pan=True), config=dict(scrollZoom=True, displaylogo=False, doubleClick="reset"))
        st.caption("Ziehen = Karte verschieben, Mausrad = zoomen (wie bei Google Maps), Doppelklick = zurücksetzen. "
                   "Mit dem × oben rechts oder einem Klick neben das Fenster schließt du die Karte.")

    @st.fragment  # Fragment: Tippen auf der Karte lädt nur die Karte neu, nicht die ganze Auswertung
    def map_panel():
        selmode = st.session_state.get(tkey, False)
        ncnt = f"mapncnt_{sig}"
        cmap, cside = st.columns([5, 1])
        with cside:
            if selmode:
                if st.button("✅ Auswahl bestätigen & laden", key=f"ok_{sig}"):
                    st.session_state[pkey] = list(st.session_state.get(dkey, []))
                    st.session_state[tkey] = False
                    st.rerun(scope="app")
                if st.button("Abbrechen", key=f"cancel_{sig}"):
                    st.session_state[tkey] = False
                    st.rerun(scope="fragment")
                st.caption("Karte ist abgeblendet. Tippe Abschnitte an (nochmal tippen = abwählen). Mausrad = zoomen, ziehen = verschieben. "
                           "Mit dem Box-/Lasso-Werkzeug in der Leiste wählst du mehrere auf einmal. "
                           "Die Auswertung startet erst nach „Auswahl bestätigen“.")
                st.markdown("**Gewählt:**  \n" + ("  \n".join(st.session_state.get(dkey, [])) or "–"))
            else:
                if st.button("🎯 Intervalle auswählen", key=f"start_{sig}"):
                    st.session_state[dkey] = [ab for ab in ckeys if st.session_state.get(ckeys[ab], False)]
                    st.session_state[tkey] = True
                    st.rerun(scope="fragment")
                if st.button("🔍 Karte vergrößern", key=f"zoom_{sig}"):
                    map_dialog()
                st.caption("Ein Klick auf den Track öffnet die Karte ebenfalls vergrößert.")
        with cmap:
            if selmode:
                draft = set(st.session_state.get(dkey, []))
                fig = go.Figure()
                fig.add_trace(go.Scattergl(x=d_f.x, y=d_f.y, mode="markers", showlegend=False, hoverinfo="skip",
                                           marker=dict(size=3, color="#bbbbbb", opacity=0.12)))
                trace_secs, cxs, cys, nms = {}, [], [], []
                for ab, r in secs.iterrows():
                    if ab not in sp:
                        continue
                    sx, sy = sp[ab]
                    on = ab in draft
                    col = "#1f77b4" if r.Kurs == "Kreuz" else "#ff7f0e"
                    op = 1.0 if on else 0.3
                    fig.add_trace(go.Scatter(
                        x=sx, y=sy, mode="markers", showlegend=False, marker=dict(size=8 if on else 6, color=col, opacity=op),
                        selected=dict(marker=dict(opacity=op, color=col)), unselected=dict(marker=dict(opacity=op, color=col)),
                        hovertemplate=f"{ab}<br>ab {hms(r.t0)}, Dauer {hms(r.t1 - r.t0)}<extra></extra>"))
                    trace_secs[len(fig.data) - 1] = ab
                    cxs.append(float(np.mean(sx))); cys.append(float(np.mean(sy))); nms.append(ab)
                fig.add_trace(go.Scatter(x=cxs, y=cys, mode="text", text=nms, textfont=dict(size=11),
                                         hoverinfo="skip", showlegend=False))
                fig.update_yaxes(scaleanchor="x")
                fig.update_layout(title="Intervalle auswählen (blau = Kreuz, orange = Downwind, kräftig = gewählt)",
                                  height=560, clickmode="event+select", dragmode="pan")
                ev = st.plotly_chart(fig, on_select="rerun", selection_mode=["points", "box", "lasso"],
                                     key=f"map_{sig}_{st.session_state.get(nkey, 0)}",
                                     config=dict(scrollZoom=True, displaylogo=False))
                pts = ((ev or {}).get("selection") or {}).get("points") or []
                hit = {trace_secs[p["curve_number"]] for p in pts if p.get("curve_number") in trace_secs}
                if hit:
                    new = set(draft)
                    if len(pts) == 1:
                        new ^= hit  # einzelner Tipp: Abschnitt an-/abwählen
                    else:
                        new |= hit  # Box/Lasso: hinzufügen
                    st.session_state[dkey] = [ab for ab in secs.index if ab in new]
                    st.session_state[nkey] = st.session_state.get(nkey, 0) + 1
                    st.rerun(scope="fragment")
            else:
                ev = st.plotly_chart(track_fig(520, clickable=True), on_select="rerun", selection_mode="points",
                                     key=f"mapn_{sig}_{st.session_state.get(ncnt, 0)}")
                if ((ev or {}).get("selection") or {}).get("points"):
                    st.session_state[ncnt] = st.session_state.get(ncnt, 0) + 1  # nächste Auswahl wieder leer
                    map_dialog()

    map_panel()

    @st.fragment  # Fragment: Ebenen/Darstellung ändern lädt nur diesen Graphen neu
    def timeseries():
        st.subheader("Zeitverlauf")
        SERIES = {"Speed (kn)": (d.speed, "#1f77b4"), "VMG (kn)": (d.vmg, "#ff7f0e"), "Puls (bpm)": (d.hr, "#d62728"),
                  "Windrichtung (°)": (w + pd.Series(angdiff(d.wind, w), index=d.index), "#9467bd"),
                  "Windwinkel TWA (°)": (d.twa, "#8c564b")}
        BG = ["Schläge einfärben", "Manöver markieren"]
        a, b = st.columns([3, 2])
        layers = a.multiselect("Ebenen ein-/ausblenden", list(SERIES) + BG,
                               default=["Speed (kn)", "VMG (kn)", "Puls (bpm)"] + BG)
        mode = b.radio("Darstellung", ["Untereinander", "Überlagert (normiert)"], horizontal=True)
        names = [k for k in SERIES if k in layers and SERIES[k][0].notna().any()]
        if not names:
            st.info("Wähle mindestens eine Datenebene aus (und prüfe, ob Pulsdaten vorhanden sind).")
            return
        stacked = mode == "Untereinander"
        nrows = len(names) if stacked else 1
        fig = make_subplots(rows=nrows, cols=1, shared_xaxes=True, vertical_spacing=0.03)
        if stacked:
            for i, k in enumerate(names, 1):
                ser, col = SERIES[k]
                lo, hi = np.nanmin(ser), np.nanmax(ser)
                pad = 0.08 * (hi - lo if hi > lo else 1)
                gx, gy = gaps(d.t, ser)
                fig.add_trace(go.Scatter(x=gx, y=gy, name=k, line=dict(color=col, width=1.5)), row=i, col=1)
                fig.update_yaxes(title_text=k, range=[lo - pad, hi + pad], fixedrange=True, row=i, col=1)
            fig.update_layout(height=230 * nrows + 120)
        else:
            for k in names:
                ser, col = SERIES[k]
                lo, hi = np.nanmin(ser), np.nanmax(ser)
                norm = (ser - lo) / (hi - lo) if hi > lo else ser * 0
                gx, gy = gaps(d.t, norm)
                _, gc = gaps(d.t, ser)
                fig.add_trace(go.Scatter(x=gx, y=gy, name=k, customdata=gc, line=dict(color=col, width=1.5),
                                         hovertemplate=k + ": %{customdata:.1f}<extra></extra>"))
            fig.update_yaxes(title_text="normiert (0 = Minimum, 1 = Maximum im Zeitraum)", range=[-0.05, 1.05], fixedrange=True)
            fig.update_layout(height=480)
        # Hintergrundflächen in einem Schritt anlegen (viel schneller als einzelne add_vrect-Aufrufe)
        shapes = []

        def bands(x0, x1, color):
            for i in range(1, nrows + 1):
                shapes.append(dict(type="rect", xref="x" if i == 1 else f"x{i}",
                                   yref=("y" if i == 1 else f"y{i}") + " domain", x0=ts(x0), x1=ts(x1),
                                   y0=0, y1=1, fillcolor=color, line_width=0, layer="below"))

        if "Schläge einfärben" in layers:
            for _, Lg in legs.iterrows():
                bands(Lg.t0, Lg.t1, BG_COL[f"{Lg.Kurs}|{Lg.Bug}"])
        if "Manöver markieren" in layers:
            for _, t in mans.iterrows():
                bands(t.t0, t.t1, "rgba(110,110,110,0.35)")
        fig.update_layout(shapes=shapes)
        fig.update_xaxes(type="date", tickformat=TICK, hoverformat=TICK, title_text="Zeit (h:m:s)",
                         range=[ts(d.t.min()), ts(d.t.max())], row="all", col="all")
        fig.update_layout(hovermode="x unified", dragmode="zoom", legend=dict(orientation="h"))
        st.plotly_chart(fig, config=dict(scrollZoom=True, displaylogo=False))
        st.caption("Zoom: Bereich mit der Maus aufziehen (zoomt alle Graphen gleichzeitig, die Höhe bleibt automatisch passend), "
                   "Doppelklick = zurücksetzen. Klick auf einen Legendeneintrag blendet die Linie aus. Im überlagerten Modus ist jede Linie "
                   "auf ihren Wertebereich normiert; beim Darüberfahren siehst du die echten Werte. Hintergrund: rot/grün = Kreuz "
                   "Backbord/Steuerbord, orange = Downwind, grau = Wenden.")

    timeseries()

# ---------------------------------------------------------- Wind
with tab2:
    wp = w + angdiff(d.wind, w)
    kl = legs[legs.Kurs == "Kreuz"]
    gx, gy = gaps(d.t, wp)
    fig = go.Figure(go.Scatter(x=gx, y=gy, name="Windrichtung (gleitend 60 s)"))
    if not kl.empty:
        fig.add_trace(go.Scatter(x=tdt((kl.t0 + kl.t1) / 2), y=w + angdiff(kl.Wind, w), mode="markers",
                                 name="Ø je Kreuzschlag", marker=dict(size=9, color="black")))
    fig.add_hline(y=w, line_dash="dot", annotation_text=f"Ø {w:.0f}°")
    fig.update_layout(title="Windrichtung - ausschließlich aus Kreuzkursen berechnet",
                      xaxis_title="Zeit (h:m:s)", yaxis_title="Grad", height=420)
    fig.update_xaxes(type="date", tickformat=TICK, hoverformat=TICK)
    st.plotly_chart(fig, config=dict(scrollZoom=True, displaylogo=False))
    if not kl.empty:
        k = st.columns(3)
        dev = angdiff(kl.Wind, w)
        k[0].metric("Windschwankung (Std.abw.)", f"{np.nanstd(dev):.1f}°")
        k[1].metric("Max. Linksdreher", f"{-np.nanmin(dev):.0f}°")
        k[2].metric("Max. Rechtsdreher", f"{np.nanmax(dev):.0f}°")
    st.caption("Rechtsdrehend = Windrichtung nimmt zu (z. B. 270° → 280°). Die Referenzlinie ist der Mittelwert des gewählten Zeitraums.")

# ---------------------------------------------------------- Kreuze
with tab3:
    kr = legs[legs.Kurs == "Kreuz"]
    if kr.empty:
        st.info("Im Zeitraum gibt es keine Kreuzschläge.")
    else:
        sec = section_table(kr, mans, thr)
        st.subheader("Vergleich der Kreuze")
        flagged = sec[sec.Hinweis != ""]
        for _, r in flagged.iterrows():
            txt = (f"**{r.Abschnitt}**: Ø Speed {r['Ø Speed']:.2f} kn, das sind {r['Abw. zu übrigen (kn)']:+.2f} kn "
                   f"gegenüber dem Schnitt der übrigen Kreuze.")
            (st.warning if "langsamer" in r.Hinweis else st.success)(txt)
        if flagged.empty:
            st.success(f"Keine Ausreißer: Alle Kreuze liegen innerhalb von ±{thr:.2f} kn.")
        show(sec.drop(columns=["Kurs"]))
        st.caption("Zeile rot = deutlich langsamer, grün = deutlich schneller als die übrigen Kreuze (Schwelle: 0,20 kn). "
                   "Speed in kn, Puls in bpm.")

        bb = summarize_by(kr, ["Bug"])
        if {"Backbord", "Steuerbord"} <= set(bb.Bug):
            P, S = (bb[bb.Bug == x].iloc[0] for x in ("Backbord", "Steuerbord"))
            line = (f"- **Kreuz gesamt**: Backbord {P.Speed_kn:.2f} kn, Steuerbord {S.Speed_kn:.2f} kn "
                    f"(Differenz {P.Speed_kn - S.Speed_kn:+.2f} kn, ±{max(np.nan_to_num(P.Speed_SE), np.nan_to_num(S.Speed_SE)):.2f} Standardfehler)")
            if not (np.isnan(P.Puls) or np.isnan(S.Puls)):
                line += f"; Puls Backbord {P.Puls - S.Puls:+.1f} bpm gegenüber Steuerbord"
            st.markdown(line)

        f = px.scatter(summarize_by(kr, ["Abschnitt", "Bug"]), x="Abschnitt", y="Speed_kn", color="Bug",
                       error_y="Speed_SE", color_discrete_map=BUG_COL, category_orders={"Abschnitt": list(sec.Abschnitt)},
                       title="Ø Speed je Kreuz und Bug (± Standardfehler)")
        f.update_traces(marker_size=12)
        st.plotly_chart(f)

        @st.fragment
        def kreuz_overlay():
            met = st.radio("Overlay der Kreuze für", ["speed", "vmg", "hr"], horizontal=True,
                           format_func={"speed": "Speed", "vmg": "VMG", "hr": "Puls"}.get)
            fig = go.Figure()
            for ab, g in kr.groupby("Abschnitt", sort=False):
                seg = d[(d.t >= g.t0.min()) & (d.t <= g.t1.max())]
                fig.add_trace(go.Scatter(x=tdt(seg.t - g.t0.min()), y=seg[met].rolling(10, center=True, min_periods=1).mean(), name=ab))
            fig.update_layout(title="Kreuze übereinandergelegt (10 s geglättet, Start = 0 s)",
                              xaxis_title="Zeit seit Kreuzstart (h:m:s)", height=400)
            fig.update_xaxes(type="date", tickformat=TICK, hoverformat=TICK)
            st.plotly_chart(fig, config=dict(scrollZoom=True, displaylogo=False))

        kreuz_overlay()

        if kr.Puls.notna().any():
            f = px.scatter(kr, x="Speed", y="Puls", color="Bug", size="Dauer", color_discrete_map=BUG_COL,
                           hover_data=["Abschnitt"], title="Puls vs. Speed je Kreuzschlag")
            st.plotly_chart(f)

        kp = leg_points(d, legs, "Kreuz")
        if not kp.empty:
            kp["TWA_bin"] = kp.twa // 2 * 2 + 1
            kb = kp.groupby(["Bug", "TWA_bin"]).agg(Speed=("speed", "mean"), VMG=("vmg", "mean"),
                                                    n=("speed", "size")).reset_index()
            kb = kb[kb.n >= 10]
            if not kb.empty:
                a, b = st.columns(2)
                for col, y in [(a, "Speed"), (b, "VMG")]:
                    f = px.line(kb, x="TWA_bin", y=y, color="Bug", markers=True, color_discrete_map=BUG_COL,
                                title=f"{y} (kn) nach Windwinkel (2°-Klassen, mind. 10 s)")
                    f.update_xaxes(title_text="Windwinkel (°), kleiner = höher am Wind")
                    col.plotly_chart(f)
            f = px.histogram(kp, x="twa", color="Abschnitt", barmode="overlay", opacity=0.6, histnorm="percent",
                             title="Zeitanteil nach Windwinkel (je Kreuz)")
            f.update_xaxes(title_text="Windwinkel (°)")
            st.plotly_chart(f)
        with st.expander("Alle Kreuzschläge im Detail"):
            det = kr.assign(Start=kr.t0.map(hms), Dauer=kr.Dauer.map(hms))[["Abschnitt", "Bug", "Start", "Dauer", "Speed", "VMG", "Puls",
                                                   "TWA", "Heading", "Wind", "Winddrehung", "Abw_Speed", "Hinweis"]]
            show(det)
        st.caption("Puls reagiert mit ca. 20-30 s Verzögerung, bei kurzen Schlägen ist er nur bedingt vergleichbar. "
                   "Die ersten 10 s nach jeder Wende sind aus den Schlag-Mittelwerten herausgerechnet. Der Windwinkel auf der Kreuz "
                   "ist relativ zum lokalen Wind berechnet; aussagekräftig sind vor allem Unterschiede zwischen Kreuzen und Bügen.")

# ---------------------------------------------------------- Wenden
with tab4:
    if mans.empty:
        st.info("Keine Wenden erkannt.")
    else:
        k = st.columns(3)
        k[0].metric("Ø Speedverlust", f"{mans.Speed_Verlust_kn.mean():.2f} kn")
        k[1].metric("Ø Erholzeit", hms(mans.Erholzeit_s.mean()))
        k[2].metric("Ø Distanzverlust", f"{mans.Distanzverlust_m.mean():.1f} m")
        show(mans.assign(Erholzeit_s=mans.Erholzeit_s.map(hms))[["Abschnitt", "Von", "Nach", "Speed_vorher", "Speed_min", "Speed_Verlust_kn", "Erholzeit_s",
                   "Distanzverlust_m", "Puls", "Hinweis"]])
        gm = mans.groupby("Von")[["Speed_Verlust_kn", "Erholzeit_s", "Distanzverlust_m"]].mean().round(2)
        gm["Erholzeit_s"] = gm["Erholzeit_s"].map(hms)
        st.dataframe(gm)
        st.plotly_chart(maneuver_overlay(d, mans, "Wende"))
    st.caption("Distanzverlust = Meter, die du gegenüber ungestörter Fahrt (VMG vor der Wende) gegen den Wind verlierst. "
               "Als Ausreißer markiert: mehr als 1,5 Standardabweichungen über dem Mittel (ab 4 Wenden). "
               "Wind und VMG stammen aus dem gewählten Zeitraum.")

# ---------------------------------------------------------- Downwind
with tab5:
    dw = leg_points(d, legs, "Vorwind")
    if dw.empty:
        st.info("Im Zeitraum gibt es keine Downwind-Schläge.")
    else:
        dw["tief"] = dw.twa >= deep

        def dw_row(g):
            r = {"Ø Windwinkel (°)": g.twa.mean(), "Anteil tief (%)": 100 * g.tief.mean(),
                 "Ø Speed": g.speed.mean(), "Ø VMG": g.vmg.mean(), "Ø Puls": g.hr.mean()}
            for flag, nm in [(False, "normal"), (True, "tief")]:
                x = g[g.tief == flag]
                r[f"Speed {nm}"] = x.speed.mean() if len(x) >= 15 else np.nan
                r[f"VMG {nm}"] = x.vmg.mean() if len(x) >= 15 else np.nan
            return r

        tab_ab = pd.DataFrame([{"Abschnitt": ab, **dw_row(g)} for ab, g in dw.groupby("Abschnitt", sort=False)])
        st.subheader("Wie tief fährst du?")
        for _, r in tab_ab.iterrows():
            line = (f"- **{r.Abschnitt}**: Ø Windwinkel {r['Ø Windwinkel (°)']:.0f}°, "
                    f"{r['Anteil tief (%)']:.0f} % der Zeit auf tiefem Kurs (Windwinkel ab {deep}°).")
            if not (np.isnan(r["VMG tief"]) or np.isnan(r["VMG normal"])):
                line += f" VMG tiefer Kurs gegenüber normalem Kurs: {r['VMG tief'] - r['VMG normal']:+.2f} kn."
            st.markdown(line)
        st.markdown("**Pro Downwind**")
        show(tab_ab)

        dw["TWA_bin"] = dw.twa // 5 * 5 + 2.5
        bins = dw.groupby("TWA_bin").agg(Speed=("speed", "mean"), VMG=("vmg", "mean"),
                                                  n=("speed", "size")).reset_index()
        bins = bins[bins.n >= 10]
        if not bins.empty:
            a, b = st.columns(2)
            for col, y in [(a, "Speed"), (b, "VMG")]:
                f = px.line(bins, x="TWA_bin", y=y, markers=True,
                            title=f"{y} (kn) nach Windwinkel (5°-Klassen, mind. 10 s)")
                f.add_vline(x=deep, line_dash="dot", annotation_text="tief ab")
                f.update_xaxes(title_text="Windwinkel (°), 180° = direkt vor dem Wind")
                col.plotly_chart(f)
        f = px.histogram(dw, x="twa", color="Abschnitt", barmode="overlay", opacity=0.6, histnorm="percent",
                         nbins=36, title="Zeitanteil nach Windwinkel (je Downwind)")
        f.add_vline(x=deep, line_dash="dot", annotation_text="tief ab")
        f.update_xaxes(title_text="Windwinkel (°)")
        st.plotly_chart(f)
    st.caption("Der Windwinkel ist der Winkel zwischen deinem Kurs und der Windrichtung (180° = direkt vor dem Wind). "
               "Es wird keine Aussage über die Baumseite getroffen. „Tiefer Kurs“ = Windwinkel ab 170°. "
               "Der Winkel hängt vom Wind ab, der aus der Kreuz geschätzt wurde; Winddreher zwischen Kreuz und Downwind "
               "verschieben alle Werte. Nutze die Werte deshalb vor allem für Vergleiche (Downwind 1 vs. 2).")
