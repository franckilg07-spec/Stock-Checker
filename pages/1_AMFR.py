import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from xgboost import XGBRegressor
from scipy.stats import spearmanr

st.set_page_config(page_title="AMFR Signal", page_icon="🧭", layout="wide")
st.title("🧭 AMFR – Momentum, Regime & XGBoost")
st.caption("Preisbasierte Version mit Walk-Forward. Lehrzweck, keine Anlageberatung.")

H = 21
EMB = 42
DEFAULT = ("NVDA,AAPL,MSFT,AMZN,GOOGL,META,AVGO,AMD,TSM,ASML,"
           "JPM,XOM,JNJ,PG,KO,CAT,NEE,LIN,COST,UNH")
LABELS = {2: "Stark Kaufen", 1: "Kaufen", 0: "Neutral", -1: "Verkaufen", -2: "Stark Verkaufen"}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def download(tickers, start="2012-01-01"):
    raw = yf.download(list(tickers) + ["^GSPC", "^VIX"], start=start,
                      auto_adjust=True, progress=False)["Close"]
    return raw


def xs_z(df):
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
    return np.tanh(z.clip(-3, 3))


def build_panel(raw, tickers):
    tickers = [t for t in tickers if t in raw.columns]
    px = raw[tickers].dropna(how="all").ffill()
    mkt = raw["^GSPC"].reindex(px.index).ffill()
    vix = raw["^VIX"].reindex(px.index).ffill()
    ret = px.pct_change()
    vol = ret.rolling(60).std() * np.sqrt(252)

    def mom(n, skip=0):
        return (px.shift(skip) / px.shift(n) - 1) / vol

    M3, M6, M12 = mom(63), mom(126), mom(252, 21)
    M = 0.3 * xs_z(M3) + 0.35 * xs_z(M6) + 0.35 * xs_z(M12)

    mkt_trend = mkt / mkt.rolling(200).mean() - 1
    mkt_slope = mkt.rolling(200).mean().pct_change(20)
    vix_pct = vix.rolling(252).rank(pct=True)
    mkt_dd = mkt / mkt.cummax() - 1
    disp = M.std(axis=1)

    fwd = px.shift(-H) / px - 1
    ex = fwd.sub(fwd.mean(axis=1), axis=0)
    y = ex.rank(axis=1, pct=True) - 0.5

    def stack(d, name):
        s = d.stack()
        s.name = name
        return s

    df = pd.concat([stack(M, "M"), stack(M3, "M3"), stack(vol, "vol"), stack(y, "y")], axis=1)
    for name, s in {"trend": mkt_trend, "slope": mkt_slope, "vixp": vix_pct,
                    "dd": mkt_dd, "disp": disp}.items():
        df[name] = df.index.get_level_values(0).map(s)
    df = df.sort_index()
    feats = ["M", "M3", "vol", "trend", "slope", "vixp", "dd", "disp"]
    return df, feats, px, ret


def fit(tr, feats):
    mc = "(1" + ",0" * (len(feats) - 1) + ")"
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                        subsample=0.7, colsample_bytree=0.7, min_child_weight=50,
                        reg_lambda=10, monotone_constraints=mc, random_state=42,
                        n_jobs=2).fit(tr[feats], tr["y"])


def to_signal(p):
    q = p.groupby(level=0).rank(pct=True)
    s = pd.Series(0, index=p.index)
    s[q > 0.80] = 1
    s[q > 0.95] = 2
    s[q < 0.20] = -1
    s[q < 0.05] = -2
    return s


def walk_forward(df, feats, step_months=3, warmup_years=5):
    dates = df.index.get_level_values(0)
    start = dates.min() + pd.DateOffset(years=warmup_years)
    preds = []
    for t in pd.date_range(start, dates.max(), freq="MS")[::step_months]:
        tr = df[dates <= t - pd.Timedelta(days=EMB)].dropna(subset=feats + ["y"])
        te = df[(dates >= t) & (dates < t + pd.DateOffset(months=step_months))].dropna(subset=feats)
        if len(tr) < 5000 or te.empty:
            continue
        preds.append(pd.Series(fit(tr, feats).predict(te[feats]), index=te.index))
    return pd.concat(preds)


def backtest(sig, px, ret):
    w = sig.clip(lower=0).unstack().fillna(0)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    w = w.resample("MS").first().reindex(px.index, method="ffill").shift(1)
    first = sig.index.get_level_values(0).min()
    w = w.loc[w.index > first].fillna(0)
    cost = w.diff().abs().sum(axis=1) * 0.002
    pnl = (w * ret.loc[w.index]).sum(axis=1) - cost
    bench = ret.loc[pnl.index].mean(axis=1)
    return pnl.dropna(), bench.dropna()


def sharpe(r):
    return r.mean() / r.std() * np.sqrt(252)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def run_all(tickers, step_months):
    raw = download(tickers)
    df, feats, px, ret = build_panel(raw, tickers)
    pred = walk_forward(df, feats, step_months)
    sig = to_signal(pred)

    d = pd.concat([pred.rename("p"), df["y"]], axis=1).dropna()
    ic = d.groupby(level=0).apply(lambda g: spearmanr(g.p, g.y)[0])
    groups = d.assign(s=sig).groupby("s")["y"].mean()

    dates = df.index.get_level_values(0)
    last = df[dates == dates.max()].dropna(subset=feats)
    train = df[dates <= dates.max() - pd.Timedelta(days=EMB)].dropna(subset=feats + ["y"])
    m = fit(train, feats)
    cur = to_signal(pd.Series(m.predict(last[feats]), index=last.index))
    cur.index = cur.index.get_level_values(1)

    pnl, bench = backtest(sig, px, ret)
    return dict(ic=ic, groups=groups, cur=cur, pnl=pnl, bench=bench,
                asof=dates.max(), n=len(px.columns))


# ---------- UI ----------
with st.sidebar:
    st.header("AMFR Einstellungen")
    text = st.text_area("Aktien-Universum (Komma-getrennt)", DEFAULT, height=140)
    step = st.select_slider("Neu trainieren alle … Monate", options=[1, 3, 6], value=3)
    run = st.button("Berechnung starten", type="primary")

tickers = tuple(t.strip().upper() for t in text.split(",") if t.strip())

if "amfr" not in st.session_state:
    st.session_state["amfr"] = None
if run:
    with st.spinner("Lade Daten und trainiere das Modell (kann einige Minuten dauern) ..."):
        try:
            st.session_state["amfr"] = run_all(tickers, step)
        except Exception as e:
            st.error(f"Fehler: {e}")

res = st.session_state["amfr"]
if res is None:
    st.info("Klicke links auf **Berechnung starten**. Mit 20 Titeln testest du nur, ob die Pipeline läuft.")
    st.stop()

st.subheader("Aktuelles Signal")
focus = st.selectbox("Aktie", list(res["cur"].index),
                     index=list(res["cur"].index).index("NVDA") if "NVDA" in res["cur"].index else 0)
v = int(res["cur"].loc[focus])
st.metric(f"{focus} (Stand {res['asof']:%d.%m.%Y})", LABELS[v], f"Score {v:+d}")
tbl = pd.DataFrame({"Signal": res["cur"].map(lambda x: LABELS[int(x)]), "Score": res["cur"]})
st.dataframe(tbl.sort_values("Score", ascending=False), use_container_width=True)

st.subheader("Qualität des Modells")
ic = res["ic"]
c1, c2 = st.columns(2)
c1.metric("Rang-IC (Mittel)", f"{ic.mean():.3f}")
c2.metric("IC / Std", f"{ic.mean() / ic.std():.2f}")
st.caption("Ein IC von 0,02 bis 0,05 ist realistisch. Deutlich mehr deutet meist auf einen Fehler hin.")
g = res["groups"].rename(lambda s: LABELS[int(s)])
st.bar_chart(g)

st.subheader("Backtest (nur Long, 0,2 % Kosten)")
eq = pd.DataFrame({"AMFR": (1 + res["pnl"]).cumprod(),
                   "Gleichgewichtet": (1 + res["bench"]).cumprod()})
fig = go.Figure()
for col in eq.columns:
    fig.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, mode="lines"))
fig.update_layout(template="plotly_dark", height=420, hovermode="x unified",
                  margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)
s1, s2 = st.columns(2)
s1.metric("Sharpe AMFR", f"{sharpe(res['pnl']):.2f}")
s2.metric("Sharpe Gleichgewichtet", f"{sharpe(res['bench']):.2f}")
st.caption("Survivorship Bias: Die heutige Liste enthält Gewinner. Fundamentaldaten und Sentiment fehlen bewusst.")
