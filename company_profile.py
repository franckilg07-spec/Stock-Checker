import pandas as pd
import requests
import streamlit as st
import yfinance as yf

LANGS = {"English": "en", "Deutsch": "de", "Français": "fr"}
_I = {"en": 0, "de": 1, "fr": 2}

TX = {
    "app_title": ("📈 Stock Valuation Checker v3", "📈 Aktien-Bewertungs-Check v3", "📈 Analyse de valorisation v3"),
    "app_caption": ("Relative valuation + net-debt-adjusted DCF + scenarios + reverse DCF + technical charts. Educational, not advice.",
                    "Relative Bewertung + DCF mit Nettoschulden + Szenarien + Reverse-DCF + technische Charts. Lehrzweck, keine Anlageberatung.",
                    "Valorisation relative + DCF ajusté de la dette nette + scénarios + DCF inversé + graphiques techniques. Usage pédagogique, pas un conseil."),
    "inputs": ("Inputs", "Eingaben", "Paramètres"),
    "ticker_or_name": ("Ticker or company name", "Ticker oder Firmenname", "Symbole ou nom de l'entreprise"),
    "select_match": ("Select match", "Treffer auswählen", "Choisir le résultat"),
    "no_match": ("No match found. Using the text as a ticker.", "Kein Treffer. Der Text wird als Ticker verwendet.",
                 "Aucun résultat. Le texte est utilisé comme symbole."),
    "peers": ("Peers (comma-separated)", "Vergleichsfirmen (Komma-getrennt)", "Entreprises comparables (séparées par des virgules)"),
    "dcf_assumptions": ("DCF assumptions", "DCF-Annahmen", "Hypothèses DCF"),
    "fcf_growth": ("FCF growth, years 1-5", "FCF-Wachstum, Jahre 1-5", "Croissance du FCF, années 1-5"),
    "wacc": ("Discount rate (WACC)", "Diskontsatz (WACC)", "Taux d'actualisation (WACC)"),
    "terminal_growth": ("Terminal growth", "Ewiges Wachstum", "Croissance terminale"),
    "proj_years": ("Projection years", "Prognosejahre", "Années de projection"),
    "no_price": ("No price data found.", "Keine Kursdaten gefunden.", "Aucune donnée de cours trouvée."),
    "p_header": ("Company profile", "Unternehmensprofil", "Profil de l'entreprise"),
    "p_business": ("Core business", "Kerngeschäft", "Activité principale"),
    "p_summary_note": ("Business description from Yahoo Finance (English original).",
                       "Geschäftsbeschreibung von Yahoo Finance (englisches Original).",
                       "Description de l'activité de Yahoo Finance (original en anglais)."),
    "p_translate": ("Translate description with AI", "Beschreibung mit KI übersetzen", "Traduire la description avec l'IA"),
    "p_translate_nokey": ("Translation needs the secret PPLX_API_KEY in Streamlit Secrets.",
                          "Die Übersetzung braucht das Secret PPLX_API_KEY in den Streamlit-Secrets.",
                          "La traduction nécessite le secret PPLX_API_KEY dans les secrets Streamlit."),
    "p_lang_name": ("English", "German", "French"),
    "p_facts": ("Key facts", "Eckdaten", "Chiffres clés"),
    "p_sector": ("Sector", "Sektor", "Secteur"),
    "p_industry": ("Industry", "Branche", "Industrie"),
    "p_country": ("Country", "Land", "Pays"),
    "p_employees": ("Employees", "Mitarbeiter", "Employés"),
    "p_mcap": ("Market cap", "Marktkapitalisierung", "Capitalisation boursière"),
    "p_revenue": ("Revenue (TTM)", "Umsatz (12 Monate)", "Chiffre d'affaires (12 mois)"),
    "p_margin": ("Net margin", "Nettomarge", "Marge nette"),
    "p_beta": ("Beta", "Beta", "Bêta"),
    "p_range": ("52-week range", "52-Wochen-Spanne", "Fourchette 52 semaines"),
    "p_div": ("Dividend yield", "Dividendenrendite", "Rendement du dividende"),
    "p_website": ("Website", "Webseite", "Site web"),
    "p_mgmt": ("Management", "Management", "Direction"),
    "p_name": ("Name", "Name", "Nom"),
    "p_title": ("Position", "Position", "Fonction"),
    "p_analysts": ("Analyst view", "Analystenmeinung", "Avis des analystes"),
    "p_target": ("Mean price target", "Durchschnittliches Kursziel", "Objectif de cours moyen"),
    "p_reco": ("Consensus", "Konsens", "Consensus"),
    "p_nanalysts": ("Number of analysts", "Anzahl Analysten", "Nombre d'analystes"),
    "p_holders": ("Ownership and institutions", "Eigentümer und Institutionen", "Actionnariat et institutions"),
    "p_insiders": ("Held by insiders", "Gehalten von Insidern", "Détenu par les initiés"),
    "p_inst": ("Held by institutions", "Gehalten von Institutionen", "Détenu par les institutions"),
    "p_top_inst": ("Largest institutional holders", "Größte institutionelle Anteilseigner", "Principaux détenteurs institutionnels"),
    "p_top_fund": ("Largest mutual fund holders", "Größte Fonds-Anteilseigner", "Principaux fonds détenteurs"),
    "p_famous": ("Well-known investors among the holders: {x}", "Bekannte Investoren unter den Haltern: {x}",
                 "Investisseurs connus parmi les détenteurs : {x}"),
    "p_nofamous": ("No well-known investor among the listed holders.", "Kein bekannter Investor unter den gelisteten Haltern.",
                   "Aucun investisseur connu parmi les détenteurs listés."),
    "p_noholders": ("No holder data available.", "Keine Halterdaten verfügbar.", "Aucune donnée de détenteurs disponible."),
    "p_holder_note": ("Holder data comes from Yahoo Finance filings and can be delayed or incomplete. It is not a full portfolio view of any investor.",
                      "Die Halterdaten stammen aus Meldungen bei Yahoo Finance und können verzögert oder unvollständig sein. Sie zeigen kein vollständiges Portfolio eines Investors.",
                      "Les données proviennent de dépôts publiés par Yahoo Finance et peuvent être retardées ou incomplètes. Ce n'est pas une vue complète du portefeuille d'un investisseur."),
    "na": ("n/a", "k. A.", "n.d."),
    "reco_strong_buy": ("Strong buy", "Stark kaufen", "Achat fort"),
    "reco_buy": ("Buy", "Kaufen", "Acheter"),
    "reco_hold": ("Hold", "Halten", "Conserver"),
    "reco_underperform": ("Underperform", "Untergewichten", "Sous-performance"),
    "reco_sell": ("Sell", "Verkaufen", "Vendre"),
}

FAMOUS = ["berkshire", "bridgewater", "renaissance", "soros", "pershing", "tiger global", "scion",
          "third point", "citadel", "two sigma", "appaloosa", "duquesne", "greenlight", "valueact",
          "elliott", "coatue", "baupost", "viking global", "lone pine", "d1 capital", "icahn"]


def tt(key, **kw):
    s = TX[key][_I[st.session_state.get("lang", "en")]]
    return s.format(**kw) if kw else s


def lang_selector():
    names, codes = list(LANGS), list(LANGS.values())
    cur = codes.index(st.session_state.get("lang", "en"))
    ch = st.sidebar.selectbox("🌐 Language / Sprache / Langue", names, index=cur, key="lang_select")
    st.session_state["lang"] = LANGS[ch]


def _n(x):
    return float(x) if isinstance(x, (int, float)) and x == x else None


def _big(x):
    x = _n(x)
    if x is None:
        return tt("na")
    for lim, suf in ((1e12, " T"), (1e9, " B"), (1e6, " M")):
        if abs(x) >= lim:
            return f"{x / lim:,.1f}{suf}"
    return f"{x:,.0f}"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _holders(symbol):
    tk = yf.Ticker(symbol)
    out = {}
    for name in ("institutional_holders", "mutualfund_holders"):
        try:
            d = getattr(tk, name)
            out[name] = d if d is not None else pd.DataFrame()
        except Exception:
            out[name] = pd.DataFrame()
    return out


def _translate(text):
    try:
        key = st.secrets["PPLX_API_KEY"]
    except Exception:
        st.warning(tt("p_translate_nokey"))
        return None
    try:
        r = requests.post("https://api.perplexity.ai/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": "sonar", "messages": [
                              {"role": "system", "content": "Translate the user's text into " + tt("p_lang_name")
                               + ". Return only the translation, no comments."},
                              {"role": "user", "content": text}]}, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        st.error(str(e))
        return None


def render_profile(info, symbol):
    st.header(tt("p_header"))
    name = info.get("longName") or info.get("shortName") or symbol
    st.subheader(name)

    st.markdown("*" + tt("p_business") + "*")
    summary = info.get("longBusinessSummary")
    if summary:
        shown = st.session_state.get("tr_" + symbol + st.session_state.get("lang", "en"), summary)
        st.write(shown)
        if st.session_state.get("lang", "en") != "en":
            if st.button(tt("p_translate"), key="trbtn_" + symbol):
                res = _translate(summary)
                if res:
                    st.session_state["tr_" + symbol + st.session_state["lang"]] = res
                    st.rerun()
        else:
            st.caption(tt("p_summary_note"))
    else:
        st.write(tt("na"))

    st.markdown("*" + tt("p_facts") + "*")
    lo, hi = _n(info.get("fiftyTwoWeekLow")), _n(info.get("fiftyTwoWeekHigh"))
    dy = _n(info.get("dividendRate")), _n(info.get("currentPrice") or info.get("regularMarketPrice"))
    div = f"{dy[0] / dy[1] * 100:.2f}%" if dy[0] and dy[1] else tt("na")
    facts = [
        (tt("p_sector"), info.get("sector") or tt("na")),
        (tt("p_industry"), info.get("industry") or tt("na")),
        (tt("p_country"), info.get("country") or tt("na")),
        (tt("p_employees"), f"{int(info['fullTimeEmployees']):,}" if _n(info.get("fullTimeEmployees")) else tt("na")),
        (tt("p_mcap"), _big(info.get("marketCap"))),
        (tt("p_revenue"), _big(info.get("totalRevenue"))),
        (tt("p_margin"), f"{info['profitMargins'] * 100:.1f}%" if _n(info.get("profitMargins")) is not None else tt("na")),
        (tt("p_beta"), f"{info['beta']:.2f}" if _n(info.get("beta")) else tt("na")),
        (tt("p_range"), f"{lo:,.2f} - {hi:,.2f}" if lo and hi else tt("na")),
        (tt("p_div"), div),
        (tt("p_website"), info.get("website") or tt("na")),
    ]
    st.dataframe(pd.DataFrame(facts, columns=["", ""]), hide_index=True, width="stretch")

    off = info.get("companyOfficers") or []
    if off:
        st.markdown("*" + tt("p_mgmt") + "*")
        rows = [{tt("p_name"): o.get("name"), tt("p_title"): o.get("title")} for o in off[:6]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    tgt = _n(info.get("targetMeanPrice"))
    if tgt:
        st.markdown("*" + tt("p_analysts") + "*")
        c = st.columns(3)
        c[0].metric(tt("p_target"), f"{tgt:,.2f}")
        reco = str(info.get("recommendationKey") or "").replace("-", "_").replace("none", "")
        c[1].metric(tt("p_reco"), tt("reco_" + reco) if ("reco_" + reco) in TX else tt("na"))
        n = info.get("numberOfAnalystOpinions")
        c[2].metric(tt("p_nanalysts"), f"{int(n)}" if _n(n) else tt("na"))

    st.markdown("*" + tt("p_holders") + "*")
    ins, inst = _n(info.get("heldPercentInsiders")), _n(info.get("heldPercentInstitutions"))
    c = st.columns(2)
    c[0].metric(tt("p_insiders"), f"{ins * 100:.1f}%" if ins is not None else tt("na"))
    c[1].metric(tt("p_inst"), f"{inst * 100:.1f}%" if inst is not None else tt("na"))
    h = _holders(symbol)
    inst_df, fund_df = h["institutional_holders"], h["mutualfund_holders"]
    if inst_df.empty and fund_df.empty:
        st.info(tt("p_noholders"))
    else:
        if not inst_df.empty:
            st.markdown("*" + tt("p_top_inst") + "*")
            st.dataframe(inst_df.head(10), hide_index=True, width="stretch")
        if not fund_df.empty:
            st.markdown("*" + tt("p_top_fund") + "*")
            st.dataframe(fund_df.head(10), hide_index=True, width="stretch")
        names = []
        for d in (inst_df, fund_df):
            if not d.empty:
                col = "Holder" if "Holder" in d.columns else d.columns[0]
                names += [x for x in d[col].astype(str) if any(f in x.lower() for f in FAMOUS)]
        names = list(dict.fromkeys(names))
        st.write(tt("p_famous", x=", ".join(names)) if names else tt("p_nofamous"))
    st.caption(tt("p_holder_note"))
