import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from company_profile import tt, lang_selector, render_profile

st.set_page_config(page_title="Stock Valuation Checker", page_icon="📈", layout="wide")
lang_selector()
st.title("📈 Stock Valuation Checker v3")
st.caption("Relative valuation + net-debt-adjusted DCF + scenarios + reverse DCF + technical charts. Educational, not advice.")

# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker):
    t = yf.Ticker(ticker)
    info = t.info or {}
    hist = t.history(period="5y")
    try:
        cf = t.cashflow
    except Exception:
        cf = pd.DataFrame()
    return info, hist, cf

@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(sym):
    return yf.Ticker(sym).history(period="5y")

@st.cache_data(ttl=3600, show_spinner=False)
def search_symbols(query):
    try:
        quotes = yf.Search(query, max_results=10).quotes
    except Exception:
        return []
    out = []
    for q in quotes:
        if q.get("quoteType") in ("EQUITY", "ETF"):
            label = f"{q.get('symbol')} — {q.get('longname') or q.get('shortname')} ({q.get('exchDisp', q.get('exchange', ''))})"
            out.append((label, q["symbol"]))
    return out

def base_fcf(info, cf):
    try:
        if cf is not None and not cf.empty and "Free Cash Flow" in cf.index:
            s = cf.loc["Free Cash Flow"].dropna().iloc[:4]
            if len(s):
                return float(s.mean()), f"avg of last {len(s)} annual FCFs"
    except Exception:
        pass
    v = info.get("freeCashflow")
    return (float(v), "TTM FCF (yfinance)") if v else (None, None)

def dcf_value(fcf, g, wacc, tg, net_debt, shares, years=5):
    if wacc <= tg or shares <= 0:
        return np.nan
    pv, cur = 0.0, fcf
    for y in range(1, years + 1):
        cur *= (1 + g)
        pv += cur / (1 + wacc) ** y
    tv = cur * (1 + tg) / (wacc - tg)
    ev = pv + tv / (1 + wacc) ** years
    return (ev - net_debt) / shares

def implied_growth(price, fcf, wacc, tg, net_debt, shares, years=5):
    lo, hi = -0.30, 0.60
    for _ in range(60):
        mid = (lo + hi) / 2
        v = dcf_value(fcf, mid, wacc, tg, net_debt, shares, years)
        if np.isnan(v):
            return np.nan
        lo, hi = (mid, hi) if v < price else (lo, mid)
    return mid

MULTIPLES = {
    "Trailing P/E": "trailingPE",
    "Forward P/E": "forwardPE",
    "Price/Book": "priceToBook",
    "EV/EBITDA": "enterpriseToEbitda",
    "Price/Sales": "priceToSalesTrailing12Months",
}

def clean(v):
    return float(v) if isinstance(v, (int, float)) and v is not None and v > 0 and np.isfinite(v) else None

def pro_chart(hist, title=""):
    d = hist.copy()
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss)
    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["SIG"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["HIST"] = d["MACD"] - d["SIG"]

    up, down = "#26a69a", "#ef5350"
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.52, 0.14, 0.17, 0.17])
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 increasing_line_color=up, decreasing_line_color=down, name="Price"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SMA50"], name="SMA 50", line=dict(color="#ffb74d", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SMA200"], name="SMA 200", line=dict(color="#4fc3f7", width=1.4)), row=1, col=1)
    vcol = [up if c >= o else down for c, o in zip(d["Close"], d["Open"])]
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=vcol, name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI 14", line=dict(color="#ba68c8", width=1.4)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)
    hcol = [up if v >= 0 else down for v in d["HIST"].fillna(0)]
    fig.add_trace(go.Bar(x=d.index, y=d["HIST"], marker_color=hcol, name="MACD hist", showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", line=dict(color="#4fc3f7", width=1.2)), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SIG"], name="Signal", line=dict(color="#ffb74d", width=1.2)), row=4, col=1)

    end = d.index[-1]
    start = end - pd.Timedelta(days=365)
    ymin = d.loc[d.index >= start, "Low"].min()
    ymax = d.loc[d.index >= start, "High"].max()
    pad = (ymax - ymin) * 0.06
    fig.update_xaxes(range=[start, end], rangeslider_visible=False,
                     rangebreaks=[dict(bounds=["sat", "mon"])], showgrid=False)
    fig.update_yaxes(range=[ymin - pad, ymax + pad], row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_xaxes(rangeselector=dict(
        buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                 dict(count=3, label="3M", step="month", stepmode="backward"),
                 dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"),
                 dict(step="all", label="All")]), row=1, col=1)
    fig.update_layout(template="plotly_dark", height=820, hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.04, x=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def pro_chart2(hist, candles=True):
    d = hist.copy()
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()
    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss)
    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["SIG"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["HIST"] = d["MACD"] - d["SIG"]

    up, down = "#26a69a", "#ef5350"
    grid = "rgba(255,255,255,0.07)"
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.58, 0.12, 0.15, 0.15])

    if candles:
        fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                     increasing=dict(line=dict(color=up, width=1), fillcolor=up),
                                     decreasing=dict(line=dict(color=down, width=1), fillcolor=down),
                                     name="Price", showlegend=False), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=d.index, y=d["Close"], name="Price", mode="lines",
                                 line=dict(color="#e0e0e0", width=2),
                                 hovertemplate="%{y:,.2f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SMA50"], name="SMA 50", mode="lines",
                             line=dict(color="#ffb74d", width=1.3), hovertemplate="%{y:,.2f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SMA200"], name="SMA 200", mode="lines",
                             line=dict(color="#4fc3f7", width=1.3), hovertemplate="%{y:,.2f}"), row=1, col=1)

    vcol = [up if c >= o else down for c, o in zip(d["Close"], d["Open"])]
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=vcol, opacity=0.7,
                         name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI 14", mode="lines",
                             line=dict(color="#ba68c8", width=1.3), showlegend=False), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", line_width=1, row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", line_width=1, row=3, col=1)
    hcol = [up if v >= 0 else down for v in d["HIST"].fillna(0)]
    fig.add_trace(go.Bar(x=d.index, y=d["HIST"], marker_color=hcol, opacity=0.6,
                         name="MACD hist", showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["MACD"], name="MACD", mode="lines",
                             line=dict(color="#4fc3f7", width=1.2), showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["SIG"], name="Signal", mode="lines",
                             line=dict(color="#ffb74d", width=1.2), showlegend=False), row=4, col=1)

    end = d.index[-1]
    start = end - pd.Timedelta(days=365)
    win = d.loc[d.index >= start]
    ymin, ymax = win["Low"].min(), win["High"].max()
    pad = (ymax - ymin) * 0.08
    last = float(d["Close"].iloc[-1])
    fig.add_hline(y=last, line_dash="dash", line_color="#9e9e9e", line_width=1,
                  annotation_text=f"{last:,.2f}", annotation_position="right", row=1, col=1)

    fig.update_xaxes(range=[start, end], rangeslider_visible=False, showgrid=False,
                     rangebreaks=[dict(bounds=["sat", "mon"])],
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor="#757575", spikedash="dot")
    fig.update_yaxes(gridcolor=grid, zeroline=False, side="right", showline=False)
    fig.update_yaxes(range=[ymin - pad, ymax + pad], tickformat=",.2f", row=1, col=1)
    fig.update_yaxes(title_text="Volume", title_font=dict(size=10), row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], tickvals=[30, 50, 70], title_font=dict(size=10), row=3, col=1)
    fig.update_yaxes(title_text="MACD", title_font=dict(size=10), row=4, col=1)
    fig.update_xaxes(rangeselector=dict(
        x=0, y=1.0, xanchor="left", yanchor="bottom",
        bgcolor="rgba(255,255,255,0.08)", activecolor="#4fc3f7",
        buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                 dict(count=3, label="3M", step="month", stepmode="backward"),
                 dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"),
                 dict(count=3, label="3Y", step="year", stepmode="backward"),
                 dict(step="all", label="All")]), row=1, col=1)
    fig.update_layout(template="plotly_dark", height=860, hovermode="x unified",
                      margin=dict(l=10, r=10, t=70, b=20),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom"),
                      font=dict(size=12), bargap=0.15,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def render_entry_check(info, hist, cf, price, net_debt, shares, growth, wacc, tg,
                       currency="USD", peers_raw=""):
    st.header("Valuation & Entry Check")

    def dcf_ps(g, w, years=5):
        try:
            fcf = float(cf.loc["Free Cash Flow"].dropna().iloc[0])
        except Exception:
            return None
        if fcf <= 0 or not shares or w <= tg:
            return None
        pv, cur_f = 0.0, fcf
        for yr in range(1, years + 1):
            cur_f *= (1 + g)
            pv += cur_f / (1 + w) ** yr
        pv += cur_f * (1 + tg) / (w - tg) / (1 + w) ** years
        return (pv - net_debt) / shares

    base = dcf_ps(growth, wacc)
    bear = dcf_ps(growth - 0.03, wacc + 0.01)
    bull = dcf_ps(growth + 0.03, wacc - 0.01)

    peers = [p.strip().upper() for p in str(peers_raw).split(",") if p.strip()]
    keys = {"Trailing P/E": "trailingPE", "Forward P/E": "forwardPE",
            "EV/EBITDA": "enterpriseToEbitda", "Price/Sales": "priceToSalesTrailing12Months"}
    peer_infos = []
    for p in peers:
        try:
            peer_infos.append(load(p)[0])
        except Exception:
            pass
    mult_rows, votes = [], []
    for label, k in keys.items():
        v = info.get(k)
        pv_list = [i.get(k) for i in peer_infos
                   if isinstance(i.get(k), (int, float)) and i.get(k) > 0]
        if isinstance(v, (int, float)) and v > 0 and pv_list:
            med = float(np.median(pv_list))
            ratio = v / med
            verdict = "cheaper" if ratio < 0.85 else ("richer" if ratio > 1.15 else "in line")
            votes.append(-1 if verdict == "cheaper" else (1 if verdict == "richer" else 0))
            mult_rows.append({"Multiple": label, "Stock": round(v, 2),
                              "Peer median": round(med, 2), "Vs peers": verdict})

    mos = None
    if base is not None and base > 0:
        mos = (base - price) / base
    if mos is not None:
        val = "Cheap" if mos >= 0.20 else ("Expensive" if mos < -0.10 else "Fairly valued")
    elif votes:
        s = sum(votes)
        val = "Cheap" if s <= -2 else ("Expensive" if s >= 2 else "Fairly valued")
    else:
        val = "Unknown"

    h = hist.copy()
    close = h["Close"]
    sma50 = close.rolling(50).mean().iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi_v = float((100 - 100 / (1 + gain / loss)).iloc[-1])
    last = float(close.iloc[-1])
    hi52 = float(close.tail(252).max())
    dd = last / hi52 - 1
    d50 = last / sma50 - 1 if pd.notna(sma50) else np.nan
    uptrend = pd.notna(sma200) and last > sma200
    golden = pd.notna(sma50) and pd.notna(sma200) and sma50 > sma200

    checks = [
        ("Price above 200-day average", "ok" if uptrend else "bad",
         f"{(last / sma200 - 1) * 100:+.1f}%" if pd.notna(sma200) else "n/a"),
        ("50-day above 200-day (golden cross)", "ok" if golden else "warn", "yes" if golden else "no"),
        ("RSI 14", "ok" if 30 <= rsi_v <= 45 else ("warn" if rsi_v > 70 or rsi_v < 30 else "neutral"),
         f"{rsi_v:.0f}"),
        ("Distance to 50-day average",
         "ok" if pd.notna(d50) and -0.03 <= d50 <= 0.03 else ("warn" if pd.notna(d50) and d50 > 0.10 else "neutral"),
         f"{d50 * 100:+.1f}%" if pd.notna(d50) else "n/a"),
        ("Drop from 52-week high", "ok" if -0.20 <= dd <= -0.05 else "neutral", f"{dd * 100:.1f}%"),
    ]
    if not uptrend:
        timing = "Downtrend: wait for the trend to turn"
    elif rsi_v > 70 or (pd.notna(d50) and d50 > 0.10):
        timing = "Extended: wait for a pullback"
    elif rsi_v <= 45 or (pd.notna(d50) and abs(d50) <= 0.03):
        timing = "Pullback in an uptrend: favorable"
    else:
        timing = "Neutral"

    if val == "Cheap" and timing.startswith("Pullback"):
        overall = "Attractive entry zone"
    elif val == "Cheap" and timing.startswith("Downtrend"):
        overall = "Cheap but falling: scale in slowly or wait"
    elif val == "Cheap":
        overall = "Cheap: entry reasonable, timing neutral"
    elif val == "Expensive":
        overall = "Expensive: wait for a lower price"
    elif val == "Fairly valued" and timing.startswith("Pullback"):
        overall = "Fair price with a pullback: acceptable entry"
    elif val == "Unknown":
        overall = "Not enough data for a valuation verdict"
    else:
        overall = "Wait / watch"

    c1, c2, c3 = st.columns(3)
    c1.metric("Valuation", val, f"{mos * 100:+.0f}% margin of safety" if mos is not None else None)
    c2.metric("Timing", timing.split(":")[0])
    c3.metric("Overall", overall.split(":")[0])
    st.info(overall)

    if base is not None:
        st.subheader("Fair value and buy zones")
        rows = [{"Level": "Fair value (base)", "Price": base},
                {"Level": "Fair value (bear)", "Price": bear},
                {"Level": "Fair value (bull)", "Price": bull}]
        for m in (0.10, 0.20, 0.30):
            rows.append({"Level": f"Buy below ({int(m * 100)}% margin of safety)", "Price": base * (1 - m)})
        zt = pd.DataFrame(rows).dropna()
        zt["Price"] = zt["Price"].map(lambda x: f"{x:,.2f} {currency}")
        st.dataframe(zt, hide_index=True, width="stretch")

        h1 = h.tail(252)
        fig = go.Figure(go.Scatter(x=h1.index, y=h1["Close"], mode="lines",
                                   line=dict(color="#e0e0e0", width=2), name="Price"))
        fig.add_hline(y=base, line_color="#81c784", line_dash="dash", annotation_text="Fair value")
        fig.add_hline(y=base * 0.8, line_color="#ffb74d", line_dash="dot", annotation_text="Buy below (20%)")
        fig.add_hline(y=base * 0.7, line_color="#ef5350", line_dash="dot", annotation_text="Buy below (30%)")
        fig.update_layout(template="plotly_dark", height=360, margin=dict(l=10, r=10, t=20, b=10),
                          showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.caption("DCF fair value not available (free cash flow missing or negative). "
                   "Verdict is based on peer multiples only.")

    if mult_rows:
        st.subheader("Multiples vs peers")
        st.dataframe(pd.DataFrame(mult_rows), hide_index=True, width="stretch")
    elif not peers:
        st.caption("Add peers in the sidebar to compare multiples.")

    st.subheader("Timing checks")
    icon = {"ok": "✅", "warn": "⚠️", "bad": "❌", "neutral": "➖"}
    st.dataframe(pd.DataFrame([{"": icon[s], "Check": n, "Value": v} for n, s, v in checks]),
                 hide_index=True, width="stretch")
    st.caption("A cheap price can get cheaper, and RSI alone is no buy signal. "
               "Results depend on your growth and discount-rate assumptions. Educational, not advice.")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Inputs")
    query = st.text_input("Ticker or company name", "AAPL").strip()
    ticker = query.upper()
    matches = search_symbols(query) if query else []
    if matches:
        labels = [m[0] for m in matches]
        choice = st.selectbox("Select match", labels)
        ticker = dict(matches)[choice]
    elif query:
        st.caption("No match found. Using the text as a ticker.")
    peers_raw = st.text_input("Peers (comma-separated)", "MSFT, GOOGL, META")
    st.subheader("DCF assumptions")
    growth = st.slider("FCF growth, years 1-5", -0.05, 0.40, 0.08, 0.01)
    wacc = st.slider("Discount rate (WACC)", 0.05, 0.18, 0.09, 0.005)
    tg = st.slider("Terminal growth", 0.0, 0.04, 0.025, 0.005)
    years = st.select_slider("Projection years", [5, 7, 10], 5)

peers = [p.strip().upper() for p in peers_raw.split(",") if p.strip() and p.strip().upper() != ticker]

if not ticker:
    st.stop()

try:
    info, hist, cf = load(ticker)
    if hist.empty:
        st.error("No price data found.")
        st.stop()

    name = info.get("longName", ticker)
    price = info.get("currentPrice") or info.get("regularMarketPrice") or float(hist["Close"].iloc[-1])
    cur = info.get("currency", "USD")
    shares = info.get("sharesOutstanding") or 0
    debt, cash = info.get("totalDebt") or 0, info.get("totalCash") or 0
    net_debt = debt - cash

    st.header(f"{name} ({ticker})")
    st.plotly_chart(pro_chart2(hist), width="stretch", config={"displayModeBar": False})
    c = st.columns(5)
    c[0].metric("Price", f"{cur} {price:,.2f}")
    c[1].metric("Sector", info.get("sector", "N/A"))
    mc = info.get("marketCap")
    c[2].metric("Market cap", f"{mc/1e9:,.1f}B" if mc else "N/A")
    c[3].metric("Net debt", f"{net_debt/1e9:,.1f}B")
    c[4].metric("Beta", f"{info.get('beta'):.2f}" if info.get("beta") else "N/A")

    # ---------- Peer comparison ----------
    peer_data = {}
    for p in peers:
        try:
            pi, _, _ = load(p)
            peer_data[p] = {k: clean(pi.get(v)) for k, v in MULTIPLES.items()}
        except Exception:
            pass
    own = {k: clean(info.get(v)) for k, v in MULTIPLES.items()}
    peer_df = pd.DataFrame(peer_data).T if peer_data else pd.DataFrame(columns=list(MULTIPLES.keys()))
    medians = peer_df.astype(float).median(numeric_only=True) if not peer_df.empty else pd.Series(dtype=float)

    st.subheader("Relative valuation")
    rows = []
    for k in MULTIPLES:
        m = medians.get(k, np.nan)
        prem = (own[k] / m - 1) * 100 if own[k] and pd.notna(m) else np.nan
        rows.append({"Metric": k, ticker: own[k], "Peer median": m, "Premium/discount %": prem})
    rel = pd.DataFrame(rows)
    st.dataframe(rel.style.format({ticker: "{:.2f}", "Peer median": "{:.2f}", "Premium/discount %": "{:+.0f}%"}, na_rep="N/A"),
                 width="stretch", hide_index=True)
    if not peer_df.empty:
        with st.expander("Peer detail"):
            st.dataframe(peer_df.astype(float).round(2), width="stretch")

    # ---------- Scoring ----------
    ABS = {"Trailing P/E": (15, 30), "Forward P/E": (14, 28), "Price/Book": (1.5, 5),
           "EV/EBITDA": (10, 20), "Price/Sales": (2, 8)}
    W = {"Trailing P/E": 1, "Forward P/E": 1.5, "Price/Book": 0.5, "EV/EBITDA": 1.5, "Price/Sales": 0.5}
    scores, reasons = [], []
    for k, v in own.items():
        if v is None:
            continue
        m = medians.get(k, np.nan)
        if pd.notna(m):
            ratio = v / m
            s = 2 if ratio < 0.7 else 1 if ratio < 0.9 else -2 if ratio > 1.4 else -1 if ratio > 1.15 else 0
            basis = f"{ratio-1:+.0%} vs peer median"
        else:
            lo, hi = ABS[k]
            s = 2 if v < lo * 0.7 else 1 if v < lo else -2 if v > hi else 0
            basis = f"absolute thresholds ({lo}/{hi})"
        scores.append((s * W[k], W[k]))
        if s:
            reasons.append(f"{k} {v:.1f}: {'cheap' if s > 0 else 'expensive'} ({basis})")

    # ---------- DCF ----------
    st.subheader("DCF (net-debt adjusted)")
    fcf, fcf_src = base_fcf(info, cf)
    dcf_ok = bool(fcf and fcf > 0 and shares)
    if dcf_ok:
        st.caption(f"Base FCF: {fcf/1e9:,.2f}B ({fcf_src}). Net debt {net_debt/1e9:,.1f}B subtracted.")
        scen = {"Bear": (growth - 0.04, wacc + 0.01, max(tg - 0.005, 0)),
                "Base": (growth, wacc, tg),
                "Bull": (growth + 0.04, wacc - 0.01, tg + 0.005)}
        srows = []
        for n_, (g, w, t) in scen.items():
            val = dcf_value(fcf, g, w, t, net_debt, shares, years)
            srows.append({"Scenario": n_, "Growth": g, "WACC": w, "Terminal g": t,
                          "Fair value": val, "vs price %": (val / price - 1) * 100})
        sdf = pd.DataFrame(srows)
        st.dataframe(sdf.style.format({"Growth": "{:.1%}", "WACC": "{:.1%}", "Terminal g": "{:.1%}",
                                       "Fair value": "{:,.2f}", "vs price %": "{:+.0f}%"}),
                     width="stretch", hide_index=True)

        bear, base, bull = sdf["Fair value"]
        pw = 0.25 * bear + 0.5 * base + 0.25 * bull
        st.write(f"**Probability-weighted value (25/50/25):** {cur} {pw:,.2f} ({(pw/price-1)*100:+.1f}%)")

        ig = implied_growth(price, fcf, wacc, tg, net_debt, shares, years)
        if pd.notna(ig):
            st.write(f"**Reverse DCF:** the current price implies ~{ig:.1%} annual FCF growth for {years} years at {wacc:.1%} WACC.")

        waccs = [wacc - 0.01, wacc - 0.005, wacc, wacc + 0.005, wacc + 0.01]
        tgs = [max(tg - 0.01, 0), max(tg - 0.005, 0), tg, tg + 0.005, tg + 0.01]
        grid = pd.DataFrame([[dcf_value(fcf, growth, w, t, net_debt, shares, years) for t in tgs] for w in waccs],
                            index=[f"{w:.1%}" for w in waccs], columns=[f"{t:.1%}" for t in tgs])
        st.caption("Sensitivity: fair value per share (rows = WACC, columns = terminal growth)")
        st.dataframe(grid.style.format("{:,.2f}"), width="stretch")

        up = (pw / price - 1) * 100
        s = 2 if up > 25 else 1 if up > 10 else -2 if up < -25 else -1 if up < -10 else 0
        scores.append((s * 3, 3))
        if s:
            reasons.append(f"Probability-weighted DCF {up:+.0f}% vs price")
    else:
        st.info("DCF skipped: free cash flow is negative or missing. Use revenue-based multiples or a different method for this company.")

    # ---------- Price context & technicals ----------
    close = hist["Close"]
    pct = (close < price).mean() * 100
    dd = (price / close.max() - 1) * 100
    st.subheader("Price chart & indicators")

    o1, o2, o3 = st.columns([1, 1, 3])
    rng = o1.selectbox("Range", ["3M", "6M", "1Y", "2Y", "5Y"], index=2)
    bench = o2.text_input("Benchmark", "SPY").upper().strip()
    overlays = o3.multiselect("Overlays", ["SMA 50", "SMA 200", "EMA 20", "Bollinger"],
                              default=["SMA 50", "SMA 200"])

    d = hist.copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d["SMA50"] = d["Close"].rolling(50).mean()
    d["SMA200"] = d["Close"].rolling(200).mean()
    d["EMA20"] = d["Close"].ewm(span=20, adjust=False).mean()
    m20, s20 = d["Close"].rolling(20).mean(), d["Close"].rolling(20).std()
    d["BBu"], d["BBl"] = m20 + 2 * s20, m20 - 2 * s20
    delta = d["Close"].diff()
    up_, dn_ = delta.clip(lower=0), -delta.clip(upper=0)
    rs = up_.ewm(alpha=1/14, adjust=False).mean() / dn_.ewm(alpha=1/14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + rs)
    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["Hist"] = d["MACD"] - d["Signal"]

    n = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "5Y": len(d)}[rng]
    v = d.tail(n)

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.52, 0.16, 0.16, 0.16])
    fig.add_trace(go.Candlestick(x=v.index, open=v["Open"], high=v["High"], low=v["Low"],
                                 close=v["Close"], name="Price"), row=1, col=1)
    if "SMA 50" in overlays:
        fig.add_trace(go.Scatter(x=v.index, y=v["SMA50"], name="SMA 50", line=dict(width=1.5)), row=1, col=1)
    if "SMA 200" in overlays:
        fig.add_trace(go.Scatter(x=v.index, y=v["SMA200"], name="SMA 200", line=dict(width=2)), row=1, col=1)
    if "EMA 20" in overlays:
        fig.add_trace(go.Scatter(x=v.index, y=v["EMA20"], name="EMA 20", line=dict(width=1)), row=1, col=1)
    if "Bollinger" in overlays:
        fig.add_trace(go.Scatter(x=v.index, y=v["BBu"], name="BB upper", line=dict(width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=v.index, y=v["BBl"], name="BB lower", line=dict(width=1, dash="dot")), row=1, col=1)

    vcol = np.where(v["Close"] >= v["Open"], "#26a69a", "#ef5350")
    fig.add_trace(go.Bar(x=v.index, y=v["Volume"], marker_color=vcol, name="Volume"), row=2, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["Volume"].rolling(50).mean(), name="Vol SMA 50",
                             line=dict(width=1)), row=2, col=1)

    fig.add_trace(go.Scatter(x=v.index, y=v["RSI"], name="RSI 14"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", row=3, col=1)

    fig.add_trace(go.Bar(x=v.index, y=v["Hist"], name="MACD hist"), row=4, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["MACD"], name="MACD"), row=4, col=1)
    fig.add_trace(go.Scatter(x=v.index, y=v["Signal"], name="Signal"), row=4, col=1)

    fig.update_layout(height=850, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.02))
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    

    last = d.iloc[-1]
    t1, t2, t3, t4 = st.columns(4)
    if pd.notna(last["SMA200"]):
        t1.metric("vs 200-day SMA", f"{(last['Close']/last['SMA200']-1)*100:+.1f}%")
    if pd.notna(last["SMA50"]) and pd.notna(last["SMA200"]):
        t2.metric("50/200 trend", "Golden (50 > 200)" if last["SMA50"] > last["SMA200"] else "Death (50 < 200)")
    t3.metric("RSI 14", f"{last['RSI']:.0f}")
    t4.metric("5Y percentile / from high", f"{pct:.0f}th / {dd:.0f}%")

    st.subheader(f"Relative performance vs {bench}")
    try:
        b = load_prices(bench)["Close"]
        b.index = pd.to_datetime(b.index).tz_localize(None).normalize()
        both = pd.concat([d["Close"].rename(ticker), b.rename(bench)], axis=1).dropna().tail(n)
        reb = both / both.iloc[0] * 100
        rel_line = reb[ticker] / reb[bench] * 100
        f2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.6, 0.4])
        f2.add_trace(go.Scatter(x=reb.index, y=reb[ticker], name=ticker), row=1, col=1)
        f2.add_trace(go.Scatter(x=reb.index, y=reb[bench], name=bench), row=1, col=1)
        f2.add_trace(go.Scatter(x=rel_line.index, y=rel_line, name=f"{ticker}/{bench} ratio"), row=2, col=1)
        f2.add_hline(y=100, line_dash="dot", row=2, col=1)
        f2.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.05))
        f2.update_yaxes(title_text="Rebased = 100", row=1, col=1)
        f2.update_yaxes(title_text="Relative strength", row=2, col=1)
        st.plotly_chart(f2, width="stretch")
        st.write(f"Over {rng}: **{ticker} {reb[ticker].iloc[-1]-100:+.1f}%** vs **{bench} {reb[bench].iloc[-1]-100:+.1f}%**")
    except Exception as ex:
        st.info(f"Benchmark data unavailable: {ex}")

    # ---------- Verdict ----------
    st.subheader("Overall verdict")
    tw = sum(w for _, w in scores)
    norm = sum(s for s, _ in scores) / tw if tw else 0
    coverage = len(scores)
    conf = "High" if coverage >= 5 else "Medium" if coverage >= 3 else "Low"
    if norm >= 0.7:
        st.markdown("### 🟢 Looks cheap / undervalued")
    elif norm <= -0.7:
        st.markdown("### 🔴 Looks expensive / overvalued")
    else:
        st.markdown("### 🟡 Looks fairly valued")
    st.write(f"Composite score: **{norm:+.2f}** (scale -2 to +2) · Confidence: **{conf}** ({coverage} usable signals)")
    for r in reasons:
        st.write(f"- {r}")

    st.warning("Simplified educational tool. Multiples from yfinance can be stale or inconsistent, and DCF output is highly "
               "sensitive to growth and WACC. For cyclical, pre-profit, or speculative companies, "
               "multiples and FCF-based DCF are often meaningless; treat the verdict as a prompt for research, not a signal.")

except Exception as e:
    st.error(f"Could not load data for {ticker}: {e}")
