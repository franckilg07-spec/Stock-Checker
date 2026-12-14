import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

DEFAULT_LANG = "de"
LANG_IDX = {"en": 0, "de": 1, "fr": 2}
TX = {
    "hdr": ("Intraday chart", "Tageschart (Intraday)", "Graphique intraday"),
    "range": ("Range", "Zeitraum", "Période"),
    "r1": ("Last session (5 min)", "Letzter Handelstag (5 Min.)", "Dernière séance (5 min)"),
    "r5": ("5 days (15 min)", "5 Tage (15 Min.)", "5 jours (15 min)"),
    "kind": ("Chart type", "Charttyp", "Type de graphique"),
    "candle": ("Candles", "Kerzen", "Chandeliers"),
    "line": ("Line", "Linie", "Ligne"),
    "ind": ("Indicators", "Indikatoren", "Indicateurs"),
    "ext": ("Include pre- and after-market", "Vor- und Nachbörse einbeziehen", "Inclure pré- et post-marché"),
    "auto": ("Auto-refresh (60 s)", "Automatisch aktualisieren (60 s)", "Actualisation auto (60 s)"),
    "vwap": ("VWAP", "VWAP", "VWAP"),
    "ema": ("EMA 20", "EMA 20", "EMA 20"),
    "prev": ("Previous close", "Vortagesschluss", "Clôture précédente"),
    "refresh": ("Refresh", "Aktualisieren", "Actualiser"),
    "last": ("Last price", "Letzter Kurs", "Dernier cours"),
    "chg_prev": ("Change vs. previous close", "Veränderung zum Vortag", "Variation vs veille"),
    "chg_rng": ("Change over range", "Veränderung im Zeitraum", "Variation sur la période"),
    "hi": ("High", "Hoch", "Plus haut"),
    "lo": ("Low", "Tief", "Plus bas"),
    "vol": ("Volume", "Volumen", "Volume"),
    "nodata": ("No intraday data available. Yahoo Finance returned nothing for this symbol.",
               "Keine Intraday-Daten verfügbar. Yahoo Finance liefert für dieses Symbol nichts.",
               "Aucune donnée intraday. Yahoo Finance n'a rien renvoyé pour ce symbole."),
    "stale": ("Last bar is {m} minutes old: the market is probably closed. Showing the latest available session.",
              "Der letzte Balken ist {m} Minuten alt: Die Börse ist vermutlich geschlossen. Gezeigt wird der letzte verfügbare Handelstag.",
              "La dernière barre date de {m} minutes : le marché est probablement fermé. Dernière séance disponible affichée."),
    "note": ("Intraday data from Yahoo Finance can be delayed by up to 15 minutes. VWAP restarts every trading day and is calculated from the displayed bars. Times are in the exchange's local time zone.",
             "Intraday-Daten von Yahoo Finance können bis zu 15 Minuten verzögert sein. Der VWAP beginnt jeden Handelstag neu und wird aus den angezeigten Balken berechnet. Zeiten in der Ortszeit der Börse.",
             "Les données intraday de Yahoo Finance peuvent avoir jusqu'à 15 minutes de retard. Le VWAP repart chaque jour et est calculé à partir des barres affichées. Heures locales de la place boursière."),
    "session": ("Last bar: {d} ({tz})", "Letzter Balken: {d} ({tz})", "Dernière barre : {d} ({tz})"),
    "chart_err": ("Chart could not be drawn ({e}). Showing a simple line instead.",
                  "Der Chart konnte nicht gezeichnet werden ({e}). Stattdessen wird eine einfache Linie gezeigt.",
                  "Le graphique n'a pas pu être dessiné ({e}). Une ligne simple est affichée."),
}


def txt(k, **kw):
    lang = st.session_state.get("lang", DEFAULT_LANG)
    s = TX[k][LANG_IDX.get(lang, 0)]
    return s.format(**kw) if kw else s


@st.cache_data(ttl=60, show_spinner=False)
def load_bars(symbol, interval, prepost):
    tk = yf.Ticker(symbol)
    h = tk.history(period="5d", interval=interval, prepost=prepost, auto_adjust=False)
    prev = None
    try:
        d = tk.history(period="10d", interval="1d", auto_adjust=False)["Close"].dropna()
        if h is not None and len(h) and len(d):
            last_day = h.index[-1].date()
            before = d[[x.date() < last_day for x in d.index]]
            prev = float(before.iloc[-1]) if len(before) else None
    except Exception:
        pass
    return h, prev


def prepare_bars(h, rng):
    h = h.copy()
    h = h[~h.index.duplicated(keep="last")].sort_index()
    for col in ("Open", "High", "Low", "Close"):
        if col not in h:
            return pd.DataFrame()
    if "Volume" not in h:
        h["Volume"] = 0.0
    h = h.dropna(subset=["Close"])
    if h.empty:
        return h
    h["Open"] = h["Open"].fillna(h["Close"])
    h["High"] = h["High"].fillna(h[["Open", "Close"]].max(axis=1))
    h["Low"] = h["Low"].fillna(h[["Open", "Close"]].min(axis=1))
    h["Volume"] = h["Volume"].fillna(0)
    if rng == "1":
        h = h[h.index.date == h.index[-1].date()]
    return h


def draw_body(symbol, rng, kind, ext, indicators):
    interval = "5m" if rng == "1" else "15m"
    try:
        raw, prev = load_bars(symbol, interval, ext)
    except Exception:
        raw, prev = pd.DataFrame(), None
    if raw is None or raw.empty:
        st.info(txt("nodata"))
        return
    h = prepare_bars(raw, rng)
    if h.empty:
        st.info(txt("nodata"))
        return

    last = float(h["Close"].iloc[-1])
    first = float(h["Close"].iloc[0])
    m = st.columns(5)
    m[0].metric(txt("last"), f"{last:,.2f}")
    if rng == "1" and prev:
        m[1].metric(txt("chg_prev"), f"{(last / prev - 1) * 100:+.2f}%", f"{last - prev:+.2f}")
    else:
        m[1].metric(txt("chg_rng"), f"{(last / first - 1) * 100:+.2f}%", f"{last - first:+.2f}")
    m[2].metric(txt("hi"), f"{float(h['High'].max()):,.2f}")
    m[3].metric(txt("lo"), f"{float(h['Low'].min()):,.2f}")
    m[4].metric(txt("vol"), f"{float(h['Volume'].sum()):,.0f}")

    tz = getattr(h.index, "tz", None)
    st.caption(txt("session", d=f"{h.index[-1]:%d.%m.%Y %H:%M}", tz=str(tz) if tz else "local"))
    try:
        now = pd.Timestamp.now(tz=tz) if tz is not None else pd.Timestamp.now()
        age = (now - h.index[-1]).total_seconds() / 60
        if age > 30:
            st.caption(txt("stale", m=int(age)))
    except Exception:
        pass

    try:
        vol = h["Volume"].astype(float)
        typical = (h["High"] + h["Low"] + h["Close"]) / 3
        day = pd.Series(h.index.date, index=h.index)
        vwap = (typical * vol).groupby(day).cumsum() / vol.groupby(day).cumsum().replace(0, np.nan)
        ema = h["Close"].ewm(span=20, adjust=False).mean()

        idx = h.index.tz_localize(None) if getattr(h.index, "tz", None) is not None else h.index
        x = list(idx.strftime("%d.%m %H:%M")) if rng == "5" else list(idx.to_pydatetime())
        o, hi_, lo_, cl = (h[k].astype(float).tolist() for k in ("Open", "High", "Low", "Close"))
        colors = ["#26a69a" if c_ >= o_ else "#ef5350" for c_, o_ in zip(cl, o)]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
        if kind == "candle":
            fig.add_trace(go.Candlestick(x=x, open=o, high=hi_, low=lo_, close=cl, name="OHLC", showlegend=False,
                                         increasing_line_color="#26a69a", decreasing_line_color="#ef5350"),
                          row=1, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=cl, mode="lines", line=dict(width=2, color="#64b5f6"),
                                     name="Close", showlegend=False), row=1, col=1)
        if "vwap" in indicators:
            fig.add_trace(go.Scatter(x=x, y=vwap.astype(float).tolist(), mode="lines", name=txt("vwap"),
                                     line=dict(color="#ffb74d", width=1.5)), row=1, col=1)
        if "ema" in indicators:
            fig.add_trace(go.Scatter(x=x, y=ema.astype(float).tolist(), mode="lines", name=txt("ema"),
                                     line=dict(color="#ba68c8", width=1.3)), row=1, col=1)
        if rng == "1" and prev:
            fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[prev, prev], mode="lines", name=txt("prev"),
                                     line=dict(color="#9e9e9e", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Bar(x=x, y=vol.tolist(), marker_color=colors, name=txt("vol"), showlegend=False),
                      row=2, col=1)
        lo_all, hi_all = min(lo_), max(hi_)
        pad = (hi_all - lo_all) * 0.05 or hi_all * 0.01
        fig.update_yaxes(range=[lo_all - pad, hi_all + pad], row=1, col=1)
        fig.update_xaxes(rangeslider_visible=False)
        if rng == "5":
            fig.update_xaxes(type="category", nticks=8, tickangle=-30)
        fig.update_layout(template="plotly_dark", height=560, margin=dict(l=10, r=10, t=20, b=10),
                          legend=dict(orientation="h", y=1.05), hovermode="x unified",
                          xaxis_rangeslider_visible=False,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.warning(txt("chart_err", e=f"{type(e)._name_}: {e}"))
        st.line_chart(h["Close"])
    st.caption(txt("note"))


def render_intraday(symbol):
    st.subheader(txt("hdr"))
    c1, c2, c3 = st.columns([2, 2, 1])
    rng = c1.radio(txt("range"), ["1", "5"], horizontal=True, key="id_rng_" + symbol,
                   format_func=lambda x: txt("r" + x))
    kind = c2.radio(txt("kind"), ["candle", "line"], horizontal=True, key="id_kind_" + symbol,
                    format_func=txt)
    c3.button(txt("refresh"), key="id_ref_" + symbol)
    d1, d2, d3 = st.columns([3, 2, 2])
    indicators = d1.multiselect(txt("ind"), ["vwap", "ema"], default=["vwap"], key="id_ind_" + symbol,
                                format_func=txt)
    ext = d2.checkbox(txt("ext"), value=False, key="id_ext_" + symbol)
    auto = d3.checkbox(txt("auto"), value=False, key="id_auto_" + symbol)

    if auto and hasattr(st, "fragment"):
        st.fragment(run_every=60)(draw_body)(symbol, rng, kind, ext, indicators)
    else:
        draw_body(symbol, rng, kind, ext, indicators)
