import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from company_profile import tt, lang_selector, render_profile, render_foundations
from intraday import render_intraday
from technicals import render_technicals, tx

st.set_page_config(page_title="Stock Valuation Checker", page_icon="📈", layout="wide")
lang_selector()

_I = {"en": 0, "de": 1, "fr": 2}
M = {
    "tab_over": ("Overview", "Überblick", "Aperçu"),
    "tab_val": ("Valuation", "Bewertung", "Valorisation"),
    "tab_found": ("Key metrics", "Kennzahlen", "Indicateurs"),
    "pfcf": ("Price/FCF", "Kurs/FCF", "Cours/FCF"),
    "pmargin": ("Profit margin", "Gewinnmarge", "Marge bénéficiaire"),
    "gmargin": ("Gross margin", "Bruttomarge", "Marge brute"),
    "fcf": ("Free cash flow", "Free Cashflow", "Flux de trésorerie libre"),
    "tab_entry": ("Entry check", "Einstiegs-Check", "Point d'entrée"),
    "tab_co": ("Company", "Unternehmen", "Entreprise"),
    "search_help": ("e.g. Apple or AAPL", "z. B. Apple oder AAPL", "p. ex. Apple ou AAPL"),
    "price": ("Price", "Kurs", "Cours"),
    "mcap": ("Market cap", "Marktkapitalisierung", "Capitalisation"),
    "pe": ("P/E", "KGV", "PER"),
    "fpe": ("Forward P/E", "Forward-KGV", "PER prévisionnel"),
    "evebitda": ("EV/EBITDA", "EV/EBITDA", "VE/EBITDA"),
    "ps": ("Price/Sales", "Kurs/Umsatz", "Cours/CA"),
    "pb": ("Price/Book", "Kurs/Buchwert", "Cours/Valeur comptable"),
    "div": ("Dividend yield", "Dividendenrendite", "Rendement du dividende"),
    "range": ("Chart range", "Chart-Zeitraum", "Période du graphique"),
    "ma": ("Moving averages (50 / 200 days)", "Gleitende Durchschnitte (50 / 200 Tage)", "Moyennes mobiles (50 / 200 jours)"),
    "rel_hdr": ("Relative performance vs peers", "Relative Performance vs. Peers", "Performance relative vs pairs"),
    "rel_note": ("Indexed to 100 at the start of the selected range.", "Indexiert auf 100 zu Beginn des gewählten Zeitraums.",
                 "Indexé à 100 au début de la période choisie."),
    "sec_rel": ("Relative valuation vs peers", "Relative Bewertung vs. Peers", "Valorisation relative vs pairs"),
    "multiple": ("Multiple", "Kennzahl", "Multiple"),
    "stock": ("Stock", "Aktie", "Action"),
    "peer_med": ("Peer median", "Peer-Median", "Médiane des pairs"),
    "vs": ("Vs peers", "Vs. Peers", "Vs pairs"),
    "cheaper": ("cheaper", "günstiger", "moins cher"),
    "richer": ("richer", "teurer", "plus cher"),
    "inline": ("in line", "im Rahmen", "similaire"),
    "no_peers": ("Add peers in the sidebar to compare multiples.", "Füge links Vergleichsfirmen hinzu, um Kennzahlen zu vergleichen.",
                 "Ajoutez des entreprises comparables dans le menu latéral pour comparer les multiples."),
    "peer_val": ("Value from peer forward P/E", "Wert über Peer-Forward-KGV", "Valeur par PER prévisionnel des pairs"),
    "sec_dcf": ("DCF with scenarios", "DCF mit Szenarien", "DCF avec scénarios"),
    "bear": ("Bear", "Pessimistisch", "Pessimiste"),
    "base": ("Base", "Basis", "Base"),
    "bull": ("Bull", "Optimistisch", "Optimiste"),
    "fv_ps": ("Fair value per share", "Fairer Wert je Aktie", "Valeur intrinsèque par action"),
    "vs_price": ("vs. price", "vs. Kurs", "vs cours"),
    "no_dcf": ("DCF not available: free cash flow is missing or negative, or the company is a bank or insurer.",
               "DCF nicht verfügbar: Free Cashflow fehlt oder ist negativ, oder es ist eine Bank bzw. ein Versicherer.",
               "DCF indisponible : flux de trésorerie libre manquant ou négatif, ou banque/assureur."),
    "sec_rev": ("Reverse DCF", "Reverse-DCF", "DCF inversé"),
    "rev_txt": ("At the current price the market implies about {g:.1%} annual FCF growth for 5 years (discount rate {w:.1%}, terminal growth {tg:.1%}).",
                "Beim aktuellen Kurs rechnet der Markt mit etwa {g:.1%} jährlichem FCF-Wachstum über 5 Jahre (Diskontsatz {w:.1%}, ewiges Wachstum {tg:.1%}).",
                "Au cours actuel, le marché anticipe environ {g:.1%} de croissance annuelle du FCF sur 5 ans (taux {w:.1%}, croissance terminale {tg:.1%})."),
    "rev_none": ("No growth rate between -20% and 50% matches the current price.",
                 "Keine Wachstumsrate zwischen -20 % und 50 % passt zum aktuellen Kurs.",
                 "Aucun taux de croissance entre -20 % et 50 % ne correspond au cours actuel."),
    "ff_hdr": ("Value ranges compared with the price", "Wertspannen im Vergleich zum Kurs", "Fourchettes de valeur comparées au cours"),
    "ff_52": ("52-week range", "52-Wochen-Spanne", "Fourchette 52 semaines"),
    "ff_dcf": ("DCF (bear to bull)", "DCF (pessimistisch bis optimistisch)", "DCF (pessimiste à optimiste)"),
    "ff_an": ("Analyst target", "Analystenziel", "Objectif des analystes"),
    "ff_peer": ("Peer-multiple value", "Peer-Multiple-Wert", "Valeur par multiples des pairs"),
    "ec_valuation": ("Valuation", "Bewertung", "Valorisation"),
    "ec_timing": ("Timing", "Timing", "Timing"),
    "ec_overall": ("Overall", "Gesamt", "Global"),
    "v_cheap": ("Cheap", "Günstig", "Bon marché"),
    "v_fair": ("Fairly valued", "Fair bewertet", "Valorisation correcte"),
    "v_exp": ("Expensive", "Teuer", "Cher"),
    "v_unk": ("Unknown", "Unbekannt", "Inconnu"),
    "t_down": ("Downtrend", "Abwärtstrend", "Tendance baissière"),
    "t_ext": ("Extended", "Überdehnt", "Surachat"),
    "t_pull": ("Pullback in uptrend", "Rücksetzer im Aufwärtstrend", "Repli en tendance haussière"),
    "t_neu": ("Neutral", "Neutral", "Neutre"),
    "o_attr": ("Attractive entry zone", "Attraktive Einstiegszone", "Zone d'entrée attrayante"),
    "o_cheapfall": ("Cheap but falling: scale in slowly or wait", "Günstig, aber fallend: langsam aufbauen oder warten",
                    "Bon marché mais en baisse : entrer progressivement ou attendre"),
    "o_cheap": ("Cheap: entry reasonable, timing neutral", "Günstig: Einstieg vertretbar, Timing neutral",
                "Bon marché : entrée raisonnable, timing neutre"),
    "o_exp": ("Expensive: wait for a lower price", "Teuer: auf einen niedrigeren Preis warten", "Cher : attendre un prix plus bas"),
    "o_fairpull": ("Fair price with a pullback: acceptable entry", "Fairer Preis mit Rücksetzer: akzeptabler Einstieg",
                   "Prix correct avec repli : entrée acceptable"),
    "o_unk": ("Not enough data for a valuation verdict", "Zu wenig Daten für ein Bewertungsurteil",
              "Données insuffisantes pour un verdict de valorisation"),
    "o_wait": ("Wait / watch", "Abwarten / beobachten", "Attendre / surveiller"),
    "buy_zones": ("Buy zones (margin of safety)", "Kaufzonen (Sicherheitsmarge)", "Zones d'achat (marge de sécurité)"),
    "buy_below": ("Buy below", "Kaufen unter", "Acheter sous"),
    "check": ("Check", "Prüfung", "Contrôle"),
    "value": ("Value", "Wert", "Valeur"),
    "c200": ("Price vs 200-day average", "Kurs vs. 200-Tage-Linie", "Cours vs moyenne à 200 jours"),
    "cgold": ("50-day above 200-day", "50-Tage über 200-Tage", "50 jours au-dessus de 200 jours"),
    "crsi": ("RSI 14", "RSI 14", "RSI 14"),
    "c50": ("Distance to 50-day average", "Abstand zur 50-Tage-Linie", "Écart à la moyenne à 50 jours"),
    "cdd": ("Drop from 52-week high", "Rückgang vom 52-Wochen-Hoch", "Baisse depuis le plus haut 52 semaines"),
    "yes": ("yes", "ja", "oui"),
    "no": ("no", "nein", "non"),
    "disclaimer": ("Educational tool, not investment advice. Results depend on your assumptions. A cheap price can get cheaper.",
                   "Lehrwerkzeug, keine Anlageberatung. Die Ergebnisse hängen von deinen Annahmen ab. Ein günstiger Kurs kann noch günstiger werden.",
                   "Outil pédagogique, pas un conseil en investissement. Les résultats dépendent de vos hypothèses. Un cours bon marché peut encore baisser."),
    "load_err": ("Could not load data for {s}.", "Daten für {s} konnten nicht geladen werden.", "Impossible de charger les données de {s}."),
}


def m(key, **kw):
    s = M[key][_I[st.session_state.get("lang", "en")]]
    return s.format(**kw) if kw else s


def num(x):
    return float(x) if isinstance(x, (int, float)) and x == x else None


# ---------- Data ----------
@st.cache_data(ttl=3600, show_spinner=False)
def load_hist(ticker):
    return yf.Ticker(ticker).history(period="5y", auto_adjust=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_info_cached(ticker):
    info = yf.Ticker(ticker).info or {}
    if len(info) < 10:
        raise ValueError("empty info")
    return info


def load(ticker):
    try:
        info = load_info_cached(ticker)
    except Exception:
        info = {}
    return info, load_hist(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def load_hist(ticker):
    return yf.Ticker(ticker).history(period="5y", auto_adjust=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_info_cached(ticker):
    info = yf.Ticker(ticker).info or {}
    if len(info) < 10:
        raise ValueError("empty info")
    return info


def load(ticker):
    try:
        info = load_info_cached(ticker)
    except Exception:
        info = {}
    return info, load_hist(ticker)


# ---------- Valuation maths ----------
def dcf_value(info, g, w, tg, years=5):
    fcf, sh = num(info.get("freeCashflow")), num(info.get("sharesOutstanding"))
    if info.get("sector") == "Financial Services" or not fcf or fcf <= 0 or not sh or w <= tg:
        return None
    nd = (num(info.get("totalDebt")) or 0) - (num(info.get("totalCash")) or 0)
    pv, f = 0.0, fcf
    for yr in range(1, years + 1):
        f *= 1 + g
        pv += f / (1 + w) ** yr
    pv += f * (1 + tg) / (w - tg) / (1 + w) ** years
    v = (pv - nd) / sh
    return v if v > 0 else None


def reverse_growth(info, price, w, tg, years=5):
    lo, hi = -0.20, 0.50
    a, b = dcf_value(info, lo, w, tg, years), dcf_value(info, hi, w, tg, years)
    if a is None or b is None or not (a <= price <= b):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        v = dcf_value(info, mid, w, tg, years)
        lo, hi = (mid, hi) if v < price else (lo, mid)
    return (lo + hi) / 2


def tech(hist):
    c = hist["Close"]
    sma50, sma200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    d = c.diff()
    rs = d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean()
    rsi = float((100 - 100 / (1 + rs)).iloc[-1])
    last = float(c.iloc[-1])
    return dict(last=last, sma50=sma50, sma200=sma200, rsi=rsi,
                d50=last / sma50 - 1 if sma50 == sma50 else None,
                d200=last / sma200 - 1 if sma200 == sma200 else None,
                dd=last / float(c.tail(252).max()) - 1)


# ---------- Sidebar ----------
with st.sidebar:
    st.header(tt("inputs"))
    q = st.text_input(tt("ticker_or_name"), value="GOOGL", help=m("search_help"))
    matches = search(q) if q.strip() else []
    if matches:
        labels = [f"{s} - {n} ({e})" for s, n, e in matches]
        sym = matches[st.selectbox(tt("select_match"), range(len(labels)), format_func=lambda i: labels[i])][0]
    else:
        st.caption(tt("no_match"))
        sym = q.strip().upper()
    peers_raw = st.text_input(tt("peers"), value="MSFT, META, AMZN")
    st.subheader(tt("dcf_assumptions"))
    growth = st.slider(tt("fcf_growth"), -0.10, 0.40, 0.08, 0.01)
    wacc = st.slider(tt("wacc"), 0.05, 0.15, 0.09, 0.005)
    tg = st.slider(tt("terminal_growth"), 0.0, 0.04, 0.025, 0.005)
    years = st.slider(tt("proj_years"), 3, 10, 5)

st.title(tt("app_title"))
st.caption(tt("app_caption"))

if not sym:
    st.stop()
try:
    info, hist = load(sym)
except Exception:
    info, hist = {}, pd.DataFrame()
if hist is None or hist.empty:
    st.error(tt("no_price"))
    st.stop()

price = num(info.get("currentPrice")) or float(hist["Close"].iloc[-1])
cur = info.get("currency", "USD")
prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else price
st.header(f"{info.get('longName') or info.get('shortName') or sym} ({sym})")
c = st.columns(4)
c[0].metric(m("price"), f"{price:,.2f} {cur}", f"{(price / prev - 1) * 100:+.2f}%")
mc = num(info.get("marketCap"))
c[1].metric(m("mcap"), f"{mc / 1e9:,.1f} B" if mc else "-")
c[2].metric(m("pe"), f"{num(info.get('trailingPE')):.1f}" if num(info.get("trailingPE")) else "-")
c[3].metric(m("fpe"), f"{num(info.get('forwardPE')):.1f}" if num(info.get("forwardPE")) else "-")
c = st.columns(4)
c[0].metric(m("evebitda"), f"{num(info.get('enterpriseToEbitda')):.1f}" if num(info.get("enterpriseToEbitda")) else "-")
c[1].metric(m("ps"), f"{num(info.get('priceToSalesTrailing12Months')):.1f}" if num(info.get("priceToSalesTrailing12Months")) else "-")
c[2].metric(m("pb"), f"{num(info.get('priceToBook')):.1f}" if num(info.get("priceToBook")) else "-")
dr = num(info.get("dividendRate"))
c[3].metric(m("div"), f"{dr / price * 100:.2f}%" if dr else "-")


def _pfcf(i):
    mc_, fc_ = num(i.get("marketCap")), num(i.get("freeCashflow"))
    return mc_ / fc_ if mc_ and fc_ and fc_ > 0 else None


def _pct(v):
    return f"{v * 100:.1f}%" if num(v) is not None else "-"


c = st.columns(4)
c[0].metric(m("pfcf"), f"{_pfcf(info):.1f}" if _pfcf(info) else "-")
c[1].metric(m("pmargin"), _pct(info.get("profitMargins")))
c[2].metric(m("gmargin"), _pct(info.get("grossMargins")))
fc0 = num(info.get("freeCashflow"))
c[3].metric(m("fcf"), f"{fc0 / 1e9:,.1f} B" if fc0 else "-")

peers = [p.strip().upper() for p in peers_raw.split(",") if p.strip() and p.strip().upper() != sym]
peer_infos = {}
for p in peers:
    try:
        peer_infos[p] = load(p)[0]
    except Exception:
        pass

for _i in [info, *peer_infos.values()]:
    _i["pfcf"] = _pfcf(_i)

base = dcf_value(info, growth, wacc, tg, years)
bear = dcf_value(info, growth - 0.03, wacc + 0.01, tg, years)
bull = dcf_value(info, growth + 0.03, wacc - 0.01, tg, years)

tabs = st.tabs([m("tab_over"), m("tab_val"), m("tab_found"), m("tab_entry"), tx("title"), m("tab_co")])

# ---------- Overview ----------
with tabs[0]:
    rng = st.radio(m("range"), ["1M", "3M", "6M", "1Y", "3Y", "All"], index=3, horizontal=True)
    days = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "All": len(hist)}[rng]
    h = hist.copy()
    h["SMA50"], h["SMA200"] = h["Close"].rolling(50).mean(), h["Close"].rolling(200).mean()
    h = h.tail(days)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"], close=h["Close"],
                                 name=sym, showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=h.index, y=h["SMA50"], name="SMA 50", line=dict(color="#ffb74d", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=h.index, y=h["SMA200"], name="SMA 200", line=dict(color="#64b5f6", width=1.4)), row=1, col=1)
    fig.add_trace(go.Bar(x=h.index, y=h["Volume"], marker_color="#607d8b", showlegend=False), row=2, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(template="plotly_dark", height=560, margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=1.05), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

    render_intraday(sym)

    st.subheader(m("rel_hdr") + f" {sym}")
    series = {sym: hist["Close"].tail(days)}
    for p in peers:
        try:
            series[p] = load(p)[1]["Close"].tail(days)
        except Exception:
            pass
    rel = pd.DataFrame(series).dropna(how="all")
    if not rel.empty:
        rel = rel / rel.bfill().iloc[0] * 100
        fr = go.Figure()
        for col in rel.columns:
            fr.add_trace(go.Scatter(x=rel.index, y=rel[col], name=col, mode="lines",
                                    line=dict(width=3 if col == sym else 1.5)))
        fr.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=20, b=10),
                         hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fr, width="stretch")
        st.caption(m("rel_note"))

# ---------- Valuation ----------
peer_val = None
with tabs[1]:
    st.subheader(m("sec_rel"))
    keys = {m("pe"): "trailingPE", m("fpe"): "forwardPE", m("evebitda"): "enterpriseToEbitda",
            m("ps"): "priceToSalesTrailing12Months", m("pb"): "priceToBook", m("pfcf"): "pfcf"}
    rows = []
    for label, k in keys.items():
        v = num(info.get(k))
        pv = [num(i.get(k)) for i in peer_infos.values() if num(i.get(k)) and num(i.get(k)) > 0]
        if v and v > 0 and pv:
            med = float(np.median(pv))
            code = "cheaper" if v / med < 0.85 else ("richer" if v / med > 1.15 else "inline")
            rows.append({m("multiple"): label, m("stock"): round(v, 2), m("peer_med"): round(med, 2), m("vs"): m(code)})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption(m("no_peers"))
    fpes = [num(i.get("forwardPE")) for i in peer_infos.values() if num(i.get("forwardPE")) and num(i.get("forwardPE")) > 0]
    eps_f, fpe_s = num(info.get("forwardEps")), num(info.get("forwardPE"))
    if fpes and eps_f and eps_f > 0:
        peer_val = float(np.median(fpes)) * eps_f
        st.metric(m("peer_val"), f"{peer_val:,.2f} {cur}", f"{(peer_val / price - 1) * 100:+.0f}% {m('vs_price')}")

    st.subheader(m("sec_dcf"))
    if base is None:
        st.info(m("no_dcf"))
    else:
        cc = st.columns(3)
        for col, key, val in zip(cc, ("bear", "base", "bull"), (bear, base, bull)):
            col.metric(m(key) + " - " + m("fv_ps"), f"{val:,.2f}" if val else "-",
                       f"{(val / price - 1) * 100:+.0f}% {m('vs_price')}" if val else None)
        st.subheader(m("sec_rev"))
        g_imp = reverse_growth(info, price, wacc, tg, years)
        st.write(m("rev_txt", g=g_imp, w=wacc, tg=tg) if g_imp is not None else m("rev_none"))

    st.subheader(m("ff_hdr"))
    bars = []
    lo52, hi52 = num(info.get("fiftyTwoWeekLow")), num(info.get("fiftyTwoWeekHigh"))
    if lo52 and hi52:
        bars.append((m("ff_52"), lo52, hi52))
    if base and bear and bull:
        bars.append((m("ff_dcf"), min(bear, bull), max(bear, bull)))
    if num(info.get("targetLowPrice")) and num(info.get("targetHighPrice")):
        bars.append((m("ff_an"), num(info.get("targetLowPrice")), num(info.get("targetHighPrice"))))
    if peer_val:
        bars.append((m("ff_peer"), peer_val * 0.9, peer_val * 1.1))
    if bars:
        ff = go.Figure(go.Bar(y=[b[0] for b in bars], x=[b[2] - b[1] for b in bars], base=[b[1] for b in bars],
                              orientation="h", marker_color="#64b5f6"))
        ff.add_vline(x=price, line_color="#ef5350", annotation_text=m("price"))
        ff.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=20, b=10),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(ff, width="stretch", config={"displayModeBar": False})
    st.caption(m("disclaimer"))

# ---------- Key metrics ----------
with tabs[2]:
    render_foundations(sym, info)

# ---------- Entry check ----------
with tabs[3]:
    tc = tech(hist)
    anchor = base or peer_val
    mos = (anchor - price) / anchor if anchor and anchor > 0 else None
    val = "unk" if mos is None else ("cheap" if mos >= 0.20 else ("exp" if mos < -0.10 else "fair"))
    up = tc["d200"] is not None and tc["d200"] > 0
    if not up:
        tm = "down"
    elif tc["rsi"] > 70 or (tc["d50"] is not None and tc["d50"] > 0.10):
        tm = "ext"
    elif tc["rsi"] <= 45 or (tc["d50"] is not None and abs(tc["d50"]) <= 0.03):
        tm = "pull"
    else:
        tm = "neu"
    if val == "cheap" and tm == "pull":
        ov = "o_attr"
    elif val == "cheap" and tm == "down":
        ov = "o_cheapfall"
    elif val == "cheap":
        ov = "o_cheap"
    elif val == "exp":
        ov = "o_exp"
    elif val == "fair" and tm == "pull":
        ov = "o_fairpull"
    elif val == "unk":
        ov = "o_unk"
    else:
        ov = "o_wait"
    vk = {"cheap": "v_cheap", "fair": "v_fair", "exp": "v_exp", "unk": "v_unk"}[val]
    tk_ = {"down": "t_down", "ext": "t_ext", "pull": "t_pull", "neu": "t_neu"}[tm]
    c = st.columns(3)
    c[0].metric(m("ec_valuation"), m(vk), f"{mos * 100:+.0f}%" if mos is not None else None)
    c[1].metric(m("ec_timing"), m(tk_))
    c[2].metric(m("ec_overall"), m(ov).split(":")[0])
    st.info(m(ov))
    if anchor:
        st.subheader(m("buy_zones"))
        zt = pd.DataFrame({m("buy_zones"): ["10%", "20%", "30%"],
                           m("buy_below"): [f"{anchor * (1 - x):,.2f} {cur}" for x in (0.10, 0.20, 0.30)]})
        st.dataframe(zt, hide_index=True, width="stretch")
    checks = [
        (m("c200"), f"{tc['d200'] * 100:+.1f}%" if tc["d200"] is not None else "-"),
        (m("cgold"), m("yes") if tc["sma50"] > tc["sma200"] else m("no")),
        (m("crsi"), f"{tc['rsi']:.0f}"),
        (m("c50"), f"{tc['d50'] * 100:+.1f}%" if tc["d50"] is not None else "-"),
        (m("cdd"), f"{tc['dd'] * 100:.1f}%"),
    ]
    st.dataframe(pd.DataFrame(checks, columns=[m("check"), m("value")]), hide_index=True, width="stretch")
    st.caption(m("disclaimer"))

# ---------- Technical ----------
with tabs[4]:
    render_technicals(hist, cur)

# ---------- Company ----------
with tabs[5]:
    render_profile(info, sym)
