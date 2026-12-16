import numpy as np
import pandas as pd
import streamlit as st

LANG_IDX = {"en": 0, "de": 1, "fr": 2}
TX = {
    "title": ("Technical analysis", "Technische Analyse", "Analyse technique"),
    "summary": ("Overall summary", "Gesamtsignal", "Synthèse globale"),
    "ma_sum": ("Moving averages", "Gleitende Durchschnitte", "Moyennes mobiles"),
    "ind_sum": ("Indicators", "Indikatoren", "Indicateurs"),
    "counts": ("Buy {b} / Neutral {n} / Sell {s}", "Kaufen {b} / Neutral {n} / Verkaufen {s}",
               "Achat {b} / Neutre {n} / Vente {s}"),
    "strong_buy": ("Strong buy", "Stark kaufen", "Achat fort"),
    "buy": ("Buy", "Kaufen", "Acheter"),
    "neutral": ("Neutral", "Neutral", "Neutre"),
    "sell": ("Sell", "Verkaufen", "Vendre"),
    "strong_sell": ("Strong sell", "Stark verkaufen", "Vente forte"),
    "ma_hdr": ("Moving averages", "Gleitende Durchschnitte", "Moyennes mobiles"),
    "period": ("Period", "Periode", "Période"),
    "signal": ("Signal", "Signal", "Signal"),
    "ind_hdr": ("Technical indicators", "Technische Indikatoren", "Indicateurs techniques"),
    "name": ("Name", "Name", "Nom"),
    "value": ("Value", "Wert", "Valeur"),
    "overbought": ("Overbought", "Überkauft", "Suracheté"),
    "oversold": ("Oversold", "Überverkauft", "Survendu"),
    "pivot_hdr": ("Pivot points (from the last daily bar)", "Pivot-Punkte (aus dem letzten Tagesbalken)",
                  "Points pivots (dernière bougie journalière)"),
    "classic": ("Classic", "Klassisch", "Classique"),
    "fib": ("Fibonacci", "Fibonacci", "Fibonacci"),
    "nodata": ("Not enough price history for a technical analysis (at least 220 daily bars needed).",
               "Zu wenig Kurshistorie für eine technische Analyse (mindestens 220 Tagesbalken nötig).",
               "Historique insuffisant pour l'analyse technique (au moins 220 bougies journalières)."),
    "note": ("Own calculation from daily Yahoo Finance prices, inspired by the layout of technical summaries on sites such as Investing.com. Thresholds are standard textbook values (for example RSI below 30 / above 70) and may differ from other sites. Educational, not investment advice.",
             "Eigene Berechnung aus den täglichen Yahoo-Finance-Kursen, angelehnt an das Layout technischer Zusammenfassungen etwa auf Investing.com. Die Schwellen sind übliche Lehrbuchwerte (z. B. RSI unter 30 / über 70) und können von anderen Seiten abweichen. Lehrwerkzeug, keine Anlageberatung.",
             "Calcul propre à partir des cours journaliers de Yahoo Finance, inspiré de la présentation des synthèses techniques de sites comme Investing.com. Les seuils sont des valeurs classiques (p. ex. RSI sous 30 / au-dessus de 70) et peuvent différer d'autres sites. Outil pédagogique, pas un conseil."),
}


def tx(key, **kw):
    s = TX[key][LANG_IDX.get(st.session_state.get("lang", "de"), 0)]
    return s.format(**kw) if kw else s


def verdict(buy, sell, total):
    if total == 0:
        return "neutral"
    net = (buy - sell) / total
    if net >= 0.5:
        return "strong_buy"
    if net >= 0.15:
        return "buy"
    if net <= -0.5:
        return "strong_sell"
    if net <= -0.15:
        return "sell"
    return "neutral"


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute(hist):
    h = hist.dropna(subset=["Close"]).copy()
    if len(h) < 220:
        return None
    c, hi, lo = h["Close"], h["High"], h["Low"]
    last = float(c.iloc[-1])
    out = {"last": last, "ma": [], "ind": []}
    for n in (5, 10, 20, 50, 100, 200):
        for kind in ("SMA", "EMA"):
            v = float((c.rolling(n).mean() if kind == "SMA" else c.ewm(span=n, adjust=False).mean()).iloc[-1])
            out["ma"].append((n, kind, v, "buy" if last > v else "sell"))

    r = float(rsi(c).iloc[-1])
    out["ind"].append(("RSI (14)", r, "buy" if r < 30 else ("sell" if r > 70 else "neutral")))

    ll, hh = lo.rolling(9).min(), hi.rolling(9).max()
    k = float((100 * (c - ll) / (hh - ll).replace(0, np.nan)).rolling(6).mean().iloc[-1])
    out["ind"].append(("STOCH (9,6)", k, "buy" if k < 20 else ("sell" if k > 80 else "neutral")))

    macd = float((c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()).iloc[-1])
    out["ind"].append(("MACD (12,26)", macd, "buy" if macd > 0 else ("sell" if macd < 0 else "neutral")))

    pc = c.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    upm, dnm = hi.diff(), -lo.diff()
    pdm = pd.Series(np.where((upm > dnm) & (upm > 0), upm, 0.0), index=h.index)
    mdm = pd.Series(np.where((dnm > upm) & (dnm > 0), dnm, 0.0), index=h.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = float(dx.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
    sig = "neutral"
    if adx > 25:
        sig = "buy" if pdi.iloc[-1] > mdi.iloc[-1] else "sell"
    out["ind"].append(("ADX (14)", adx, sig))

    tp = (hi + lo + c) / 3
    mad = tp.rolling(14).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = float(((tp - tp.rolling(14).mean()) / (0.015 * mad.replace(0, np.nan))).iloc[-1])
    out["ind"].append(("CCI (14)", cci, "buy" if cci < -100 else ("sell" if cci > 100 else "neutral")))

    h14, l14 = hi.rolling(14).max(), lo.rolling(14).min()
    wr = float((-100 * (h14 - c) / (h14 - l14).replace(0, np.nan)).iloc[-1])
    out["ind"].append(("Williams %R", wr, "buy" if wr < -80 else ("sell" if wr > -20 else "neutral")))

    roc = float((c.iloc[-1] / c.iloc[-13] - 1) * 100)
    out["ind"].append(("ROC (12)", roc, "buy" if roc > 0 else ("sell" if roc < 0 else "neutral")))

    H, L, C = float(hi.iloc[-1]), float(lo.iloc[-1]), float(c.iloc[-1])
    p = (H + L + C) / 3
    rg = H - L
    out["pivot"] = {
        "classic": [L - 2 * (H - p), p - rg, 2 * p - H, p, 2 * p - L, p + rg, H + 2 * (p - L)],
        "fib": [p - rg, p - 0.618 * rg, p - 0.382 * rg, p, p + 0.382 * rg, p + 0.618 * rg, p + rg],
    }
    return out


def count(rows, idx):
    b = sum(1 for r in rows if r[idx] == "buy")
    s = sum(1 for r in rows if r[idx] == "sell")
    return b, len(rows) - b - s, s


def render_technicals(hist, currency=""):
    st.subheader(tx("title"))
    res = compute(hist) if hist is not None and len(hist) else None
    if res is None:
        st.info(tx("nodata"))
        return
    mb, mn, ms = count(res["ma"], 3)
    ib, inn, isl = count(res["ind"], 2)
    tb, tn, ts = mb + ib, mn + inn, ms + isl
    c = st.columns(3)
    for col, label, (b, n, s) in zip(c, (tx("summary"), tx("ma_sum"), tx("ind_sum")),
                                     ((tb, tn, ts), (mb, mn, ms), (ib, inn, isl))):
        col.metric(label, tx(verdict(b, s, b + n + s)))
        col.caption(tx("counts", b=b, n=n, s=s))

    st.markdown("*" + tx("ma_hdr") + "*")
    ma = pd.DataFrame([{tx("period"): n, "SMA": f"{v:,.2f}" if k == "SMA" else "", "SMA " + tx("signal"):
                        tx(sg) if k == "SMA" else "", "EMA": f"{v:,.2f}" if k == "EMA" else "",
                        "EMA " + tx("signal"): tx(sg) if k == "EMA" else ""} for n, k, v, sg in res["ma"]])
    ma = ma.groupby(tx("period"), sort=True).agg(lambda s: "".join(s)).reset_index()
    st.dataframe(ma, hide_index=True, width="stretch")

    st.markdown("*" + tx("ind_hdr") + "*")
    ind = pd.DataFrame([{tx("name"): n, tx("value"): f"{v:,.2f}", tx("signal"): tx(sg)} for n, v, sg in res["ind"]])
    st.dataframe(ind, hide_index=True, width="stretch")

    st.markdown("*" + tx("pivot_hdr") + "*")
    cols = ["S3", "S2", "S1", "Pivot", "R1", "R2", "R3"]
    pv = pd.DataFrame([[tx("classic")] + [f"{x:,.2f}" for x in res["pivot"]["classic"]],
                       [tx("fib")] + [f"{x:,.2f}" for x in res["pivot"]["fib"]]], columns=["", *cols])
    st.dataframe(pv, hide_index=True, width="stretch")
    st.caption(tx("note"))
