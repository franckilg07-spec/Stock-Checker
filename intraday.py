import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

_I = {"en": 0, "de": 1, "fr": 2}
TX = {
    "hdr": ("Intraday chart", "Tageschart (Intraday)", "Graphique intraday"),
    "range": ("Range", "Zeitraum", "Période"),
    "r1": ("1 day (5 min)", "1 Tag (5 Min.)", "1 jour (5 min)"),
    "r5": ("5 days (15 min)", "5 Tage (15 Min.)", "5 jours (15 min)"),
    "kind": ("Chart type", "Charttyp", "Type de graphique"),
    "candle": ("Candles", "Kerzen", "Chandeliers"),
    "line": ("Line", "Linie", "Ligne"),
    "ext": ("Include pre- and after-market", "Vor- und Nachbörse einbeziehen", "Inclure pré- et post-marché"),
    "vwap": ("VWAP", "VWAP", "VWAP"),
    "prev": ("Previous close", "Vortagesschluss", "Clôture précédente"),
    "refresh": ("Refresh", "Aktualisieren", "Actualiser"),
    "last": ("Last price", "Letzter Kurs", "Dernier cours"),
    "chg": ("Change vs. previous close", "Veränderung zum Vortag", "Variation vs veille"),
    "hi": ("Day high", "Tageshoch", "Plus haut"),
    "lo": ("Day low", "Tagestief", "Plus bas"),
    "vol": ("Volume", "Volumen", "Volume"),
    "nodata": ("No intraday data available. The market may be closed or Yahoo Finance returned nothing.",
               "Keine Intraday-Daten verfügbar. Die Börse ist eventuell geschlossen oder Yahoo Finance liefert nichts.",
               "Aucune donnée intraday. Le marché est peut-être fermé ou Yahoo Finance n'a rien renvoyé."),
    "note": ("Intraday data from Yahoo Finance can be delayed by up to 15 minutes. VWAP is calculated from the displayed bars.",
             "Intraday-Daten von Yahoo Finance können bis zu 15 Minuten verzögert sein. Der VWAP wird aus den angezeigten Balken berechnet.",
             "Les données intraday de Yahoo Finance peuvent avoir jusqu'à 15 minutes de retard. Le VWAP est calculé à partir des barres affichées."),
    "session": ("Session: {d}", "Handelstag: {d}", "Séance : {d}"),
}


def _t(k, **kw):
    s = TX[k][_I[st.session_state.get("lang", "en")]]
    return s.format(**kw) if kw else s


@st.cache_data(ttl=60, show_spinner=False)
def _load(symbol, period, interval, prepost):
    tk = yf.Ticker(symbol)
    h = tk.history(period=period, interval=interval, prepost=prepost, auto_adjust=False)
    prev = None
    try:
        d = tk.history(period="10d", interval="1d", auto_adjust=False)["Close"].dropna()
        if len(h) and len(d):
            last_day = h.index[-1].date()
            before = d[[x.date() < last_day for x in d.index]]
            prev = float(before.iloc[-1]) if len(before) else None
    except Exception:
        pass
    return h, prev


def render_intraday(symbol):
    st.subheader(_t("hdr"))
    c1, c2, c3 = st.columns([2, 2, 1])
    rng = c1.radio(t("range"), ["1", "5"], horizontal=True, key="id_rng" + symbol,
                   format_func=lambda x: _t("r" + x))
    kind = c2.radio(t("kind"), ["candle", "line"], horizontal=True, key="id_kind" + symbol,
                    format_func=_t)
    c3.button(t("refresh"), key="id_ref" + symbol)
    ext = st.checkbox(t("ext"), value=False, key="id_ext" + symbol)

    period, interval = ("1d", "5m") if rng == "1" else ("5d", "15m")
    try:
        h, prev = _load(symbol, period, interval, ext)
    except Exception:
        h, prev = pd.DataFrame(), None
    if h is None or h.empty:
        st.info(_t("nodata"))
        return
    h = h.dropna(subset=["Close"]).copy()
    if rng == "1":
        h = h[h.index.date == h.index[-1].date()]

    last = float(h["Close"].iloc[-1])
    m = st.columns(4)
    m[0].metric(_t("last"), f"{last:,.2f}")
    if prev:
        m[1].metric(_t("chg"), f"{(last / prev - 1) * 100:+.2f}%", f"{last - prev:+.2f}")
    else:
        m[1].metric(_t("chg"), "-")
    m[2].metric(_t("hi"), f"{float(h['High'].max()):,.2f}")
    m[3].metric(_t("lo"), f"{float(h['Low'].min()):,.2f}")
    st.caption(_t("session", d=f"{h.index[-1]:%d.%m.%Y %H:%M}"))

    try:
        typical = (h["High"] + h["Low"] + h["Close"]) / 3
        day = pd.Series(h.index.date, index=h.index)
        vol = h["Volume"].fillna(0)
        vwap = (typical * vol).groupby(day).cumsum() / vol.groupby(day).cumsum().replace(0, np.nan)

        idx = h.index
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        x = list(idx.strftime("%d.%m %H:%M")) if rng == "5" else list(idx.to_pydatetime())
        o, hi_, lo_, cl = (h[k].astype(float).tolist() for k in ("Open", "High", "Low", "Close"))
        volume = vol.astype(float).tolist()
        colors = ["#26a69a" if c_ >= o_ else "#ef5350" for c_, o_ in zip(cl, o)]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
        if kind == "candle":
            fig.add_trace(go.Candlestick(x=x, open=o, high=hi_, low=lo_, close=cl,
                                         name="OHLC", showlegend=False), row=1, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=cl, mode="lines", line=dict(width=2), name="Close",
                                     showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=vwap.astype(float).tolist(), mode="lines", name=_t("vwap"),
                                 line=dict(color="#ffb74d", width=1.5)), row=1, col=1)
        if prev:
            fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[prev, prev], mode="lines", name=_t("prev"),
                                     line=dict(color="#9e9e9e", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Bar(x=x, y=volume, marker_color=colors, name=_t("vol"), showlegend=False),
                      row=2, col=1)
        fig.update_xaxes(rangeslider_visible=False)
        if rng == "5":
            fig.update_xaxes(type="category", nticks=8, tickangle=-30)
        fig.update_layout(template="plotly_dark", height=560, margin=dict(l=10, r=10, t=20, b=10),
                          legend=dict(orientation="h", y=1.05), hovermode="x unified",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.warning(f"Chart error ({type(e)._name_}): {e}")
        st.line_chart(h["Close"])
    st.caption(_t("note"))
