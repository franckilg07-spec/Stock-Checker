import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import xgboost as xgb
import yfinance as yf
from xgboost import XGBRegressor

st.set_page_config(page_title="AMFR", layout="wide")

MIN_STOCKS = 6

# ---------------- Language ----------------
LANGUAGES = {"English": "en", "Deutsch": "de", "Français": "fr"}
language_name = st.sidebar.selectbox("Language / Sprache / Langue", list(LANGUAGES), index=1, key="amfr_language")
LANG = LANGUAGES[language_name]


def tr(en, de, fr):
    return {"en": en, "de": de, "fr": fr}[LANG]


def number(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def fmt(value, percent=False):
    value = number(value)
    if value is None:
        return "-"
    return f"{value:.1%}" if percent else f"{value:,.2f}"


def signal_name(score):
    labels = {
        2: tr("Strong buy", "Stark kaufen", "Achat fort"),
        1: tr("Buy", "Kaufen", "Acheter"),
        0: tr("Neutral", "Neutral", "Neutre"),
        -1: tr("Sell", "Verkaufen", "Vendre"),
        -2: tr("Strong sell", "Stark verkaufen", "Vente forte"),
    }
    return labels[int(score)]


st.title("AMFR: Momentum, Valuation & Financial Health")
st.caption(tr(
    "Experimental research tool. Model signals are not personal investment recommendations.",
    "Experimentelles Analysewerkzeug. Modellsignale sind keine persönlichen Anlageempfehlungen.",
    "Outil de recherche expérimental. Les signaux ne sont pas des conseils personnalisés."))

# ---------------- Settings ----------------
DEFAULT = "NVDA,AAPL,MSFT,AMZN,GOOGL,META,AVGO,AMD,JPM,XOM,JNJ,PG,KO,CAT,NEE,LIN,COST,UNH"

with st.sidebar:
    st.header(tr("Settings", "Einstellungen", "Paramètres"))
    universe_text = st.text_area(
        tr("Stock universe, comma-separated", "Aktien-Universum, durch Kommas getrennt",
           "Univers d'actions, séparées par des virgules"),
        DEFAULT, height=150)
    growth = st.slider(tr("FCF growth: years 1-5", "FCF-Wachstum: Jahre 1-5", "Croissance du FCF : années 1-5"),
                       -0.10, 0.30, 0.08, 0.01)
    discount = st.slider(tr("Discount rate", "Diskontsatz", "Taux d'actualisation"), 0.05, 0.20, 0.10, 0.005)
    terminal = st.slider(tr("Terminal growth", "Ewiges Wachstum", "Croissance terminale"), 0.00, 0.04, 0.025, 0.005)
    calculate = st.button(tr("Load data and calculate", "Daten laden und berechnen", "Charger et calculer"),
                          type="primary")

tickers = tuple(dict.fromkeys(item.strip().upper() for item in universe_text.replace("\n", ",").split(",")
                              if item.strip()))[:40]


# ---------------- Downloads ----------------
@st.cache_data(ttl=21600, show_spinner=False)
def load_prices(symbols):
    raw = yf.download(list(symbols), period="8y", auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("No price data returned by Yahoo Finance.")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"]
        else:
            close = raw.xs("Close", axis=1, level=1)
    else:
        close = raw[["Close"]].copy()
        close.columns = [symbols[0]]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=symbols[0])
    close = close.sort_index()
    close = close.loc[~close.index.duplicated(keep="last")]
    close = close.replace([np.inf, -np.inf], np.nan)
    return close.dropna(how="all")


@st.cache_data(ttl=3600, show_spinner=False)
def load_one_info(symbol):
    info = yf.Ticker(symbol).info
    if not info or len(info) < 10:
        raise ValueError("Incomplete response from Yahoo Finance")
    return info


def load_fundamentals(symbols):
    data, errors = {}, {}
    for symbol in symbols:
        try:
            data[symbol] = load_one_info(symbol)
        except Exception as exc:
            errors[symbol] = str(exc)
        time.sleep(0.3)
    return data, errors


@st.cache_data(ttl=21600, show_spinner=False)
def load_holders(symbol):
    holders = yf.Ticker(symbol).institutional_holders
    return holders if holders is not None else pd.DataFrame()


# ---------------- AMFR model ----------------
FEATURES = ["momentum", "momentum3", "volatility", "market_trend", "market_slope", "vix_rank",
            "market_drawdown", "dispersion"]


def cross_section_z(frame):
    mean = frame.mean(axis=1)
    std = frame.std(axis=1).replace(0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return np.tanh(z.clip(-3, 3))


def stack_frame(frame, name):
    result = frame.stack()
    result.name = name
    return result


def clean_prices(close, symbols):
    close = close.ffill(limit=5)
    needed = [c for c in ("^GSPC", "^VIX") if c in close.columns]
    stocks = [s for s in symbols if s in close.columns]
    complete = close[needed].notna().all(axis=1) & (close[stocks].notna().mean(axis=1) >= 0.7)
    if complete.any():
        close = close.loc[: complete[complete].index.max()]
    return close


def make_model():
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.7,
                        colsample_bytree=0.7, min_child_weight=50, reg_lambda=10,
                        monotone_constraints="(1,0,0,0,0,0,0,0)", random_state=42, n_jobs=2)


def validate(training):
    dates = np.sort(training.index.get_level_values(0).unique())
    if len(dates) < 400:
        return None
    cut = int(len(dates) * 0.75)
    level = training.index.get_level_values(0)
    train = training.loc[level < dates[cut - 21]]
    test = training.loc[level >= dates[cut]]
    if len(train) < 3000 or len(test) < 500:
        return None
    model = make_model().fit(train[FEATURES], train["target"])
    test = test.assign(pred=model.predict(test[FEATURES]))
    daily = []
    for _, g in test.groupby(level=0):
        if len(g) >= MIN_STOCKS:
            daily.append(g["pred"].rank().corr(g["target"].rank()))
    daily = pd.Series(daily).dropna()
    if daily.empty:
        return None
    return {"ic": float(daily.mean()), "pos": float((daily > 0).mean()), "days": int(len(daily))}


def build_model(close, symbols):
    close = clean_prices(close, symbols)
    available = [s for s in symbols if s in close.columns and close[s].notna().sum() >= 300]
    if len(available) < MIN_STOCKS:
        raise ValueError(f"At least {MIN_STOCKS} stocks with sufficient price history are required "
                         f"(found {len(available)}).")
    for benchmark in ("^GSPC", "^VIX"):
        if benchmark not in close or close[benchmark].notna().sum() < 300:
            raise ValueError(f"Missing benchmark data: {benchmark}")

    latest_date = close.index.max()
    active = [s for s in available if close.loc[latest_date:, s].notna().any()]
    if len(active) < MIN_STOCKS:
        raise ValueError(f"Fewer than {MIN_STOCKS} stocks have a price on the latest data date.")

    prices = close[active]
    returns = prices.pct_change(fill_method=None)
    volatility = (returns.rolling(60).std() * np.sqrt(252)).replace(0, np.nan)
    momentum3 = (prices / prices.shift(63) - 1) / volatility
    momentum6 = (prices / prices.shift(126) - 1) / volatility
    momentum12 = (prices.shift(21) / prices.shift(252) - 1) / volatility
    momentum = (0.30 * cross_section_z(momentum3) + 0.35 * cross_section_z(momentum6)
                + 0.35 * cross_section_z(momentum12))

    market = close["^GSPC"].reindex(prices.index)
    vix = close["^VIX"].reindex(prices.index)
    sma200 = market.rolling(200).mean()
    market_features = {
        "market_trend": market / sma200 - 1,
        "market_slope": sma200.pct_change(20, fill_method=None),
        "vix_rank": vix.rolling(252).rank(pct=True),
        "market_drawdown": market / market.cummax() - 1,
        "dispersion": momentum.std(axis=1),
    }
    future_return = prices.shift(-21) / prices - 1
    target = future_return.rank(axis=1, pct=True) - 0.5

    panel = pd.concat([stack_frame(momentum, "momentum"), stack_frame(momentum3, "momentum3"),
                       stack_frame(volatility, "volatility"), stack_frame(target, "target")],
                      axis=1).sort_index()
    dates = panel.index.get_level_values(0)
    for name, series in market_features.items():
        panel[name] = dates.map(series)
    panel = panel.replace([np.inf, -np.inf], np.nan)

    cutoff = prices.index[-22]
    training = panel.loc[dates <= cutoff].dropna(subset=FEATURES + ["target"])
    current = panel.loc[dates == latest_date].dropna(subset=FEATURES)

    if len(training) < 3000:
        raise ValueError("Too few valid historical observations. Use more stocks or longer histories.")
    if len(current) < MIN_STOCKS:
        raise ValueError(f"Fewer than {MIN_STOCKS} stocks have complete current model inputs "
                         f"({len(current)} of {len(active)}).")

    check = validate(training)
    model = make_model()
    model.fit(training[FEATURES], training["target"])

    names = current.index.get_level_values(1)
    predictions = pd.Series(model.predict(current[FEATURES]), index=names, name="prediction")
    percentile = predictions.rank(pct=True)
    signals = pd.Series(0, index=names, dtype=int)
    signals.loc[percentile > 0.80] = 1
    signals.loc[percentile > 0.95] = 2
    signals.loc[percentile < 0.20] = -1
    signals.loc[percentile < 0.05] = -2

    contributions = model.get_booster().predict(xgb.DMatrix(current[FEATURES]), pred_contribs=True)
    contributions = pd.DataFrame(contributions[:, :-1], index=names, columns=FEATURES)
    relative = contributions.subtract(contributions.mean(axis=0), axis=1)

    facts = pd.DataFrame(index=names)
    for label, days in (("return3", 63), ("return6", 126)):
        facts[label] = prices.loc[latest_date, names] / prices[names].iloc[-days - 1] - 1
    facts["volatility"] = current["volatility"].to_numpy()
    facts["rank"] = predictions.rank(ascending=False, method="min").astype(int)

    return {"signals": signals, "predictions": predictions, "contributions": relative,
            "facts": facts, "date": latest_date, "validation": check, "used": list(names),
            "skipped": [s for s in symbols if s not in set(names)]}


# ---------------- Fair value ----------------
def dcf_value(info, g, rate, terminal_g):
    if info.get("sector") == "Financial Services":
        return None, "Financial company"
    fcf, shares = number(info.get("freeCashflow")), number(info.get("sharesOutstanding"))
    debt, cash = number(info.get("totalDebt")), number(info.get("totalCash"))
    if fcf is None or fcf <= 0 or shares is None or shares <= 0 or debt is None or cash is None \
            or rate <= terminal_g:
        return None, "Missing inputs or unsuitable assumptions"
    pv, projected = 0.0, fcf
    for year in range(1, 6):
        projected *= 1 + g
        pv += projected / (1 + rate) ** year
    terminal_value = projected * (1 + terminal_g) / (rate - terminal_g)
    equity = pv + terminal_value / (1 + rate) ** 5 - debt + cash
    return max(0.0, equity / shares), "Simplified DCF"


# ---------------- Health score ----------------
def points(value, bad, good):
    value = number(value)
    if value is None:
        return None
    return float(np.clip((value - bad) / (good - bad) * 100, 0, 100))


def health_score(info):
    if info.get("sector") == "Financial Services":
        return None, {}, []
    debt, cash = number(info.get("totalDebt")), number(info.get("totalCash"))
    ebitda, revenue = number(info.get("ebitda")), number(info.get("totalRevenue"))
    fcf, ocf = number(info.get("freeCashflow")), number(info.get("operatingCashflow"))
    income = number(info.get("netIncomeToCommon"))
    net_debt_ratio = (debt - cash) / ebitda if debt is not None and cash is not None and ebitda and ebitda > 0 else None
    fcf_margin = fcf / revenue if fcf is not None and revenue and revenue > 0 else None
    cash_conversion = ocf / income if ocf is not None and income and income > 0 else None
    definitions = [
        ("Balance", "Current ratio", number(info.get("currentRatio")), 0.8, 2.0),
        ("Balance", "Net debt / EBITDA", net_debt_ratio, 4.0, 0.5),
        ("Profitability", "Operating margin", number(info.get("operatingMargins")), 0.0, 0.25),
        ("Profitability", "Net margin", number(info.get("profitMargins")), 0.0, 0.20),
        ("Cash flow", "FCF margin", fcf_margin, 0.0, 0.15),
        ("Cash flow", "Operating cash flow / net income", cash_conversion, 0.5, 1.2),
    ]
    rows, groups = [], {}
    for group, indicator, value, bad, good in definitions:
        score = points(value, bad, good)
        rows.append({"Group": group, "Indicator": indicator, "Value": value, "Score": score,
                     "0 points": bad, "100 points": good})
        if score is not None:
            groups.setdefault(group, []).append(score)
    group_scores = {g: float(np.mean(v)) for g, v in groups.items()}
    valid = sum(r["Score"] is not None for r in rows)
    if len(group_scores) < 3 or valid < 4:
        return None, group_scores, rows
    return float(np.mean(list(group_scores.values()))), group_scores, rows


def make_fundamental_table(infos, close, model):
    rows = []
    for symbol, info in infos.items():
        currency, statement_currency = info.get("currency"), info.get("financialCurrency")
        price = number(info.get("currentPrice")) or number(info.get("regularMarketPrice"))
        if price is None and symbol in close:
            valid = close[symbol].dropna()
            if not valid.empty:
                price = float(valid.iloc[-1])
        fair, reason = dcf_value(info, growth, discount, terminal)
        if not currency or not statement_currency or currency != statement_currency:
            fair, reason = None, "Currency mismatch or missing currency metadata"
        upside = fair / price - 1 if fair is not None and price and price > 0 else None
        score, _, _ = health_score(info)
        dividend_rate = number(info.get("dividendRate"))
        dividend = dividend_rate / price * 100 if dividend_rate is not None and price and price > 0 else None
        amfr = signal_name(model["signals"].loc[symbol]) if model and symbol in model["signals"] else None
        rows.append({
            "Ticker": symbol, "Company": info.get("shortName", symbol), "Sector": info.get("sector", "Unknown"),
            "Currency": currency or "Unknown", "Price": price, "Fair value": fair,
            "Upside %": upside * 100 if upside is not None else None,
            "Analyst target": number(info.get("targetMeanPrice")),
            "P/E": number(info.get("trailingPE")), "Dividend %": dividend,
            "Health": score, "AMFR": amfr, "DCF status": reason,
        })
    frame = pd.DataFrame(rows).set_index("Ticker")
    for column in ("Price", "Fair value", "Upside %", "Analyst target", "P/E", "Dividend %", "Health"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def ask_assistant(question, frame):
    try:
        api_key = st.secrets.get("PPLX_API_KEY")
    except Exception:
        api_key = None
    if not api_key:
        return tr("The assistant needs the secret PPLX_API_KEY in the Streamlit secrets.",
                  "Der Assistent braucht das Secret PPLX_API_KEY in den Streamlit-Secrets.",
                  "L'assistant nécessite le secret PPLX_API_KEY dans les secrets Streamlit.")
    system = tr("You are a careful finance tutor. Answer in English using only the table below. "
                "Explain simply, mention missing data, and never give personal investment advice.",
                "Du bist ein vorsichtiger Finanz-Tutor. Antworte auf Deutsch nur anhand der Tabelle unten. "
                "Erkläre einfach, nenne fehlende Daten und gib nie persönliche Anlageberatung.",
                "Tu es un tuteur financier prudent. Réponds en français uniquement d'après le tableau "
                "ci-dessous. Explique simplement, signale les données manquantes, aucun conseil personnalisé.")
    try:
        response = requests.post(
            "https://api.perplexity.ai/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "sonar", "messages": [
                {"role": "system", "content": system + "\n\n" + frame.head(30).round(2).to_csv()},
                {"role": "user", "content": question}]},
            timeout=60)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception:
        return tr("The assistant request failed.", "Die Anfrage an den Assistenten ist fehlgeschlagen.",
                  "La requête à l'assistant a échoué.")


# ---------------- Calculate ----------------
if calculate:
    if len(tickers) < MIN_STOCKS:
        st.error(tr(f"Enter at least {MIN_STOCKS} different stocks.",
                    f"Bitte mindestens {MIN_STOCKS} verschiedene Aktien eingeben.",
                    f"Saisissez au moins {MIN_STOCKS} actions différentes."))
    else:
        with st.spinner(tr("Loading data and training the model...",
                           "Daten werden geladen und das Modell wird trainiert...",
                           "Chargement et entraînement du modèle...")):
            symbols = tuple(dict.fromkeys(tickers + ("^GSPC", "^VIX")))
            try:
                close = load_prices(symbols)
            except Exception as exc:
                close = pd.DataFrame()
                st.error(f"Prices: {exc}")
            infos, errors = load_fundamentals(tickers)
            model, model_error = None, None
            if not close.empty:
                try:
                    model = build_model(close, tickers)
                except Exception as exc:
                    model_error = str(exc)
            st.session_state["amfr_workspace_v4"] = {
                "tickers": tickers, "close": close, "infos": infos, "errors": errors,
                "model": model, "model_error": model_error}

workspace = st.session_state.get("amfr_workspace_v4")
if workspace is None:
    st.info(tr("Click 'Load data and calculate' in the sidebar. Tip: 10 to 20 stocks load most reliably.",
               "Klicke links auf 'Daten laden und berechnen'. Tipp: 10 bis 20 Aktien laden am zuverlässigsten.",
               "Cliquez sur 'Charger et calculer' à gauche. Astuce : 10 à 20 actions se chargent le mieux."))
    st.stop()

if workspace["tickers"] != tickers:
    st.warning(tr("The stock list changed. Calculate again to update the results.",
                  "Die Aktienliste wurde geändert. Bitte neu berechnen.",
                  "La liste a changé. Relancez le calcul."))

close, infos, model = workspace["close"], workspace["infos"], workspace["model"]

if workspace["model_error"]:
    st.warning("AMFR: " + workspace["model_error"])

with st.expander(tr("Data status", "Datenstatus", "État des données"),
                 expanded=bool(workspace["model_error"] or not infos)):
    status = pd.DataFrame({
        "Ticker": list(workspace["tickers"]),
        tr("Prices", "Kurse", "Cours"): [
            tr("yes", "ja", "oui") if (not close.empty and t in close.columns and close[t].notna().sum() >= 300)
            else tr("no", "nein", "non") for t in workspace["tickers"]],
        tr("Company data", "Firmendaten", "Données entreprise"): [
            tr("yes", "ja", "oui") if t in infos else tr("no", "nein", "non") for t in workspace["tickers"]],
        tr("In model", "Im Modell", "Dans le modèle"): [
            tr("yes", "ja", "oui") if model and t in model["used"] else tr("no", "nein", "non")
            for t in workspace["tickers"]],
    })
    st.dataframe(status, hide_index=True, width="stretch")
    if workspace["errors"]:
        st.json(workspace["errors"])
    st.caption(tr("Missing company data only affects fair value, health score and the screener. "
                  "The signal needs prices only.",
                  "Fehlende Firmendaten betreffen nur Fairen Wert, Health Score und Screener. "
                  "Das Signal braucht nur Kurse.",
                  "Des données d'entreprise manquantes n'affectent que valeur, score santé et screener. "
                  "Le signal ne nécessite que les cours."))

table = make_fundamental_table(infos, close, model) if infos else pd.DataFrame()

tabs = st.tabs([tr("Signal", "Signal", "Signal"), tr("Fair Value", "Fairer Wert", "Valeur intrinsèque"),
                "Health Score", "Screener", tr("Undervalued", "Unterbewertet", "Sous-évaluées"),
                tr("AI Assistant", "KI-Assistent", "Assistant IA")])

# ---------------- Tab 1: Signal ----------------
with tabs[0]:
    if model is None:
        st.warning(tr("No AMFR result. Check the data status above.",
                      "Kein AMFR-Ergebnis. Prüfe den Datenstatus oben.",
                      "Aucun résultat AMFR. Vérifiez l'état des données."))
    else:
        signal_table = pd.DataFrame({"Signal": model["signals"].map(signal_name),
                                     "Rank": model["facts"]["rank"]}).sort_values("Rank")
        st.dataframe(signal_table, width="stretch")

        check = model["validation"]
        st.subheader(tr("How reliable is the model?", "Wie verlässlich ist das Modell?",
                        "Quelle est la fiabilité du modèle ?"))
        if check:
            st.write(tr(
                f"On later days the model had not seen, its ranking had an average rank correlation of "
                f"{check['ic']:+.3f} with the real outcomes (0 = no skill, 1 = perfect). It was positive on "
                f"{check['pos']:.0%} of {check['days']} days.",
                f"An späteren Tagen, die das Modell nicht kannte, hatte seine Rangfolge eine durchschnittliche "
                f"Rangkorrelation von {check['ic']:+.3f} mit den echten Ergebnissen (0 = keine Aussagekraft, "
                f"1 = perfekt). Sie war an {check['pos']:.0%} von {check['days']} Tagen positiv.",
                f"Sur des jours ultérieurs inconnus du modèle, son classement avait une corrélation de rang "
                f"moyenne de {check['ic']:+.3f} avec les résultats réels (0 = aucune capacité, 1 = parfait). "
                f"Positive sur {check['pos']:.0%} des {check['days']} jours."))
            st.caption(tr("Values near 0 mean the signal is hardly better than chance. This is one test on "
                          "your stock list, not proof of future results.",
                          "Werte nahe 0 heißen: kaum besser als Zufall. Das ist ein Test auf deiner Aktienliste, "
                          "kein Beweis für künftige Ergebnisse.",
                          "Des valeurs proches de 0 : à peine mieux que le hasard. C'est un test sur votre "
                          "liste, pas une preuve pour l'avenir."))
        else:
            st.caption(tr("Not enough history to test the model on later data.",
                          "Zu wenig Historie, um das Modell auf späteren Daten zu testen.",
                          "Historique insuffisant pour tester le modèle."))

        selected = st.selectbox(tr("Stock", "Aktie", "Action"), list(signal_table.index), key="signal_stock")
        st.metric(selected, signal_name(model["signals"].loc[selected]))
        rank, count = int(model["facts"].loc[selected, "rank"]), len(model["signals"])
        st.write(tr(
            f"Forecast rank: {rank} of {count}. The model estimates relative performance over the next 21 "
            "trading sessions, not the probability of a positive return.",
            f"Prognose-Rang: {rank} von {count}. Das Modell schätzt die relative Entwicklung über die nächsten "
            "21 Handelstage, nicht die Wahrscheinlichkeit eines Kursgewinns.",
            f"Rang prévu : {rank} sur {count}. Le modèle estime la performance relative sur 21 séances, "
            "pas la probabilité d'un rendement positif."))

        facts = model["facts"].loc[selected]
        a, b, c = st.columns(3)
        a.metric("3M", fmt(facts["return3"], percent=True))
        b.metric("6M", fmt(facts["return6"], percent=True))
        c.metric(tr("Volatility", "Schwankung", "Volatilité"), fmt(facts["volatility"], percent=True))

        st.subheader(tr("Why this rating?", "Warum diese Einstufung?", "Pourquoi cette note ?"))
        contributions = model["contributions"].loc[selected]
        feature_labels = {
            "momentum": tr("Relative momentum", "Relatives Momentum", "Momentum relatif"),
            "momentum3": tr("3-month momentum", "3-Monats-Momentum", "Momentum sur 3 mois"),
            "volatility": tr("Volatility", "Schwankung", "Volatilité"),
            "market_trend": tr("Market trend", "Markttrend", "Tendance du marché"),
            "market_slope": tr("Market slope", "Steigung des Markttrends", "Pente du marché"),
            "vix_rank": "VIX",
            "market_drawdown": tr("Market drawdown", "Marktrückgang", "Baisse du marché"),
            "dispersion": tr("Momentum dispersion", "Momentum-Streuung", "Dispersion du momentum"),
        }
        positive = contributions[contributions > 0.002].nlargest(2)
        negative = contributions[contributions < -0.002].nsmallest(2)
        if not positive.empty:
            st.write(tr("Raises the relative forecast: ", "Erhöht die relative Prognose: ",
                        "Augmente la prévision relative : ") + ", ".join(feature_labels[k] for k in positive.index))
        if not negative.empty:
            st.write(tr("Lowers the relative forecast: ", "Senkt die relative Prognose: ",
                        "Réduit la prévision relative : ") + ", ".join(feature_labels[k] for k in negative.index))
        ordered = contributions.sort_values()
        figure = go.Figure(go.Bar(x=ordered.values, y=[feature_labels[k] for k in ordered.index], orientation="h",
                                  marker_color=["#43a047" if v >= 0 else "#e53935" for v in ordered]))
        figure.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=20),
                             xaxis_title=tr("Contribution relative to the average stock",
                                            "Beitrag gegenüber der Durchschnittsaktie",
                                            "Contribution par rapport à l'action moyenne"))
        st.plotly_chart(figure, width="stretch")
        st.caption(tr(
            "Contributions explain the model output, not economic causes. Signals use percentile thresholds "
            "(above 95% strong buy, above 80% buy, below 20% sell, below 5% strong sell); small lists give "
            "uneven categories.",
            "Die Beiträge erklären die Modellausgabe, keine wirtschaftlichen Ursachen. Perzentil-Schwellen: "
            "über 95 % stark kaufen, über 80 % kaufen, unter 20 % verkaufen, unter 5 % stark verkaufen; "
            "kleine Listen ergeben ungleiche Kategorien.",
            "Les contributions expliquent le modèle, pas les causes économiques. Seuils de percentile : "
            "plus de 95 % achat fort, plus de 80 % acheter, moins de 20 % vendre, moins de 5 % vente forte ; "
            "les petites listes créent des catégories inégales."))
        st.caption(f"Data: {model['date']:%Y-%m-%d}")
        if model["skipped"]:
            st.caption(tr("Not in the model: ", "Nicht im Modell: ", "Hors modèle : ") + ", ".join(model["skipped"]))

# ---------------- Tabs 2-5 need company data ----------------
def need_data():
    if table.empty:
        st.info(tr("No company data available from Yahoo Finance right now. Check the data status above, "
                   "wait a few minutes and calculate again.",
                   "Zurzeit liefert Yahoo Finance keine Firmendaten. Prüfe den Datenstatus oben, warte ein paar "
                   "Minuten und berechne erneut.",
                   "Yahoo Finance ne fournit pas de données d'entreprise pour le moment. Vérifiez l'état des "
                   "données, patientez quelques minutes et relancez."))
        return True
    return False


with tabs[1]:
    if not need_data():
        selected = st.selectbox(tr("Stock", "Aktie", "Action"), list(table.index), key="fair_stock")
        row = table.loc[selected]
        a, b, c = st.columns(3)
        a.metric(tr("Price", "Kurs", "Cours"), f"{fmt(row['Price'])} {row['Currency']}")
        b.metric(tr("Fair value", "Fairer Wert", "Valeur intrinsèque"), f"{fmt(row['Fair value'])} {row['Currency']}")
        c.metric(tr("Estimated upside", "Geschätzter Spielraum", "Potentiel"),
                 f"{row['Upside %']:+.1f}%" if pd.notna(row["Upside %"]) else "-")
        if pd.notna(row["Fair value"]):
            zones = pd.DataFrame({
                tr("Margin of safety", "Sicherheitsmarge", "Marge de sécurité"): ["10%", "20%", "30%"],
                tr("Buy below", "Kaufen unter", "Acheter sous"): [row["Fair value"] * k for k in (0.9, 0.8, 0.7)]})
            st.dataframe(zones, hide_index=True, width="stretch")
        else:
            st.info(str(row["DCF status"]))
            if pd.notna(row["Analyst target"]):
                st.write(tr("Analyst target price (for orientation): ", "Analysten-Kursziel (zur Orientierung): ",
                            "Objectif des analystes (à titre indicatif) : ") + f"{fmt(row['Analyst target'])} {row['Currency']}")
        st.caption(tr(
            "Simplified five-year FCF DCF with terminal growth; net debt is deducted. Financial firms and "
            "currency mismatches are excluded. These are scenarios, not price targets.",
            "Vereinfachtes FCF-DCF über fünf Jahre mit ewigem Wachstum; Nettoschulden werden abgezogen. "
            "Finanzunternehmen und Währungsabweichungen werden ausgeschlossen. Das sind Szenarien, keine Kursziele.",
            "DCF simplifié sur cinq ans avec croissance terminale ; dette nette déduite. Sociétés financières "
            "et devises incompatibles exclues. Scénarios, pas objectifs de cours."))

with tabs[2]:
    if not need_data():
        selected = st.selectbox(tr("Stock", "Aktie", "Action"), list(table.index), key="health_stock")
        score, group_scores, rows = health_score(infos[selected])
        st.metric("Health Score", f"{score:.0f} / 100" if score is not None else "-")
        if group_scores:
            st.dataframe(pd.DataFrame.from_dict(group_scores, orient="index", columns=["Score"]).round(1),
                         width="stretch")
        if rows:
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption(tr(
            "Custom heuristic, not a validated credit rating. Values are scored linearly between the shown "
            "thresholds (0-100); the three groups count equally. At least four indicators from all three groups "
            "are required. Financial firms are excluded.",
            "Eigene Heuristik, kein validiertes Kreditrating. Werte werden zwischen den gezeigten Schwellen "
            "linear auf 0-100 abgebildet; die drei Gruppen zählen gleich. Mindestens vier Kennzahlen aus allen "
            "drei Gruppen nötig. Finanzunternehmen werden ausgeschlossen.",
            "Heuristique propre, pas une notation de crédit validée. Interpolation linéaire entre les seuils "
            "(0-100) ; trois groupes de poids égal. Au moins quatre indicateurs couvrant les trois groupes. "
            "Sociétés financières exclues."))

with tabs[3]:
    if not need_data():
        sectors = sorted(table["Sector"].dropna().unique())
        chosen = st.multiselect(tr("Sector", "Sektor", "Secteur"), sectors, default=sectors)
        a, b = st.columns(2)
        max_pe = a.number_input(tr("Maximum P/E", "Maximales KGV", "PER maximal"), min_value=0.0, value=100.0)
        min_div = b.number_input(tr("Minimum dividend yield %", "Minimale Dividendenrendite %",
                                    "Rendement minimal du dividende %"), min_value=0.0, value=0.0)
        a, b = st.columns(2)
        min_health = a.slider(tr("Minimum Health Score", "Minimaler Health Score", "Score de santé minimal"), 0, 100, 0)
        min_up = b.number_input(tr("Minimum estimated upside %", "Minimaler geschätzter Spielraum %",
                                   "Potentiel estimé minimal %"), value=-100.0)
        include_missing = st.checkbox(tr("Include stocks with missing filter values",
                                         "Aktien mit fehlenden Filterwerten einschließen",
                                         "Inclure les valeurs de filtrage manquantes"), value=True)
        mask = table["Sector"].isin(chosen)
        for column, condition in (("P/E", (table["P/E"] > 0) & (table["P/E"] <= max_pe)),
                                  ("Dividend %", table["Dividend %"] >= min_div),
                                  ("Health", table["Health"] >= min_health),
                                  ("Upside %", table["Upside %"] >= min_up)):
            mask &= (condition | table[column].isna()) if include_missing else condition
        filtered = table.loc[mask]
        st.write(f"{len(filtered)} / {len(table)}")
        st.dataframe(filtered.round(2), width="stretch")
        st.download_button(tr("Download CSV", "CSV herunterladen", "Télécharger CSV"),
                           filtered.to_csv().encode("utf-8"), file_name="amfr_screener.csv", mime="text/csv")

with tabs[4]:
    if not need_data():
        st.subheader(tr("Potentially undervalued stocks in your list",
                        "Potenziell unterbewertete Aktien deiner Liste",
                        "Actions potentiellement sous-évaluées de votre liste"))
        top = table[(table["Upside %"] >= 15) & (table["Health"] >= 40)].sort_values(
            "Upside %", ascending=False).head(10)
        st.caption(tr("Filter: estimated upside at least 15%, Health Score at least 40. Only your list is searched.",
                      "Filter: geschätzter Spielraum mindestens 15 %, Health Score mindestens 40. Es wird nur "
                      "deine Liste durchsucht.",
                      "Filtre : potentiel d'au moins 15 %, score de santé d'au moins 40. Seule votre liste "
                      "est examinée."))
        if top.empty:
            st.info(tr("No stock meets both conditions right now.", "Zurzeit erfüllt keine Aktie beide Bedingungen.",
                       "Aucune action ne remplit les deux conditions."))
        else:
            st.dataframe(top.round(2), width="stretch")

        st.subheader(tr("Institutional holders", "Institutionelle Anteilseigner", "Détenteurs institutionnels"))
        holder_stock = st.selectbox(tr("Stock", "Aktie", "Action"), list(table.index), key="holders_stock")
        if st.button(tr("Load holders", "Anteilseigner laden", "Charger les détenteurs")):
            try:
                holders = load_holders(holder_stock)
                if holders.empty:
                    st.info(tr("No holder data returned.", "Keine Anteilseignerdaten geliefert.",
                               "Aucune donnée retournée."))
                else:
                    st.dataframe(holders, hide_index=True, width="stretch")
            except Exception as exc:
                st.error(str(exc))
        st.caption(tr("Yahoo holder data can be delayed or incomplete and is not a complete investor portfolio.",
                      "Yahoo-Anteilseignerdaten können verzögert oder unvollständig sein und zeigen kein "
                      "vollständiges Investorenportfolio.",
                      "Les données Yahoo peuvent être retardées ou incomplètes et ne montrent pas un "
                      "portefeuille complet."))

with tabs[5]:
    st.caption(tr(
        "Independent assistant using the Perplexity API. API usage can incur charges. Your question and the "
        "stock table are sent to the API only when you click Ask.",
        "Eigener Assistent mit Perplexity-API. API-Aufrufe können Kosten verursachen. Deine Frage und die "
        "Aktientabelle werden erst beim Klick auf Fragen an die API gesendet.",
        "Assistant indépendant utilisant l'API Perplexity. Des frais peuvent s'appliquer. Votre question et le "
        "tableau ne sont envoyés qu'en cliquant sur Demander."))
    if table.empty:
        need_data()
    else:
        question = st.text_area(tr("Your question", "Deine Frage", "Votre question"), key="amfr_question")
        if st.button(tr("Ask", "Fragen", "Demander")) and question.strip():
            with st.spinner("..."):
                st.session_state["amfr_answer"] = ask_assistant(question.strip(), table)
        if st.session_state.get("amfr_answer"):
            st.write(st.session_state["amfr_answer"])
