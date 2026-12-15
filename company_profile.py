import datetime as dt

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

LANGS = {"English": "en", "Deutsch": "de", "Français": "fr"}
DEFAULT_LANG = "de"
LANG_IDX = {"en": 0, "de": 1, "fr": 2}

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
    "p_translate_err": ("Translation failed. Check your API key and credits.",
                        "Übersetzung fehlgeschlagen. Prüfe API-Schlüssel und Guthaben.",
                        "La traduction a échoué. Vérifiez la clé API et les crédits."),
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
    "p_metrics": ("Financial quality", "Finanzielle Qualität", "Qualité financière"),
    "m_gross": ("Gross margin", "Bruttomarge", "Marge brute"),
    "m_opm": ("Operating margin", "Operative Marge", "Marge opérationnelle"),
    "m_roe": ("Return on equity", "Eigenkapitalrendite", "Rentabilité des fonds propres"),
    "m_revg": ("Revenue growth (YoY)", "Umsatzwachstum (Vorjahr)", "Croissance du CA (an)"),
    "m_de": ("Debt / equity", "Verschuldung / Eigenkapital", "Dette / fonds propres"),
    "m_fcf": ("Free cash flow", "Free Cashflow", "Flux de trésorerie libre"),
    "m_eps": ("EPS (TTM)", "Gewinn je Aktie (12 Monate)", "BPA (12 mois)"),
    "m_feps": ("EPS (forward)", "Gewinn je Aktie (erwartet)", "BPA (prévisionnel)"),
    "p_mgmt": ("Management", "Management", "Direction"),
    "p_name": ("Name", "Name", "Nom"),
    "p_title": ("Position", "Position", "Fonction"),
    "p_analysts": ("Analyst view", "Analystenmeinung", "Avis des analystes"),
    "p_target": ("Mean price target", "Durchschnittliches Kursziel", "Objectif de cours moyen"),
    "p_target_range": ("Target range", "Kurszielspanne", "Fourchette d'objectifs"),
    "p_reco": ("Consensus", "Konsens", "Consensus"),
    "p_nanalysts": ("Number of analysts", "Anzahl Analysten", "Nombre d'analystes"),
    "p_upside": ("{u:+.1f}% vs. current price", "{u:+.1f}% zum aktuellen Kurs", "{u:+.1f}% vs cours actuel"),
    "p_holders": ("Ownership and institutions", "Eigentümer und Institutionen", "Actionnariat et institutions"),
    "p_insiders": ("Held by insiders", "Gehalten von Insidern", "Détenu par les initiés"),
    "p_inst": ("Held by institutions", "Gehalten von Institutionen", "Détenu par les institutions"),
    "p_top_inst": ("Largest institutional holders", "Größte institutionelle Anteilseigner", "Principaux détenteurs institutionnels"),
    "p_top_fund": ("Largest mutual fund holders", "Größte Fonds-Anteilseigner", "Principaux fonds détenteurs"),
    "h_holder": ("Holder", "Inhaber", "Détenteur"),
    "h_pct": ("% of shares", "% der Aktien", "% des actions"),
    "h_shares": ("Shares", "Aktien", "Actions"),
    "h_value": ("Value", "Wert", "Valeur"),
    "h_change": ("Change", "Veränderung", "Variation"),
    "h_date": ("Reported", "Gemeldet", "Déclaré"),
    "p_famous": ("Well-known investors among the holders: {x}", "Bekannte Investoren unter den Haltern: {x}",
                 "Investisseurs connus parmi les détenteurs : {x}"),
    "p_nofamous": ("No well-known investor among the listed holders.", "Kein bekannter Investor unter den gelisteten Haltern.",
                   "Aucun investisseur connu parmi les détenteurs listés."),
    "p_noholders": ("No holder data available.", "Keine Halterdaten verfügbar.", "Aucune donnée de détenteurs disponible."),
    "p_holder_note": ("Holder data comes from Yahoo Finance filings and can be delayed or incomplete. It is not a full portfolio view of any investor.",
                      "Die Halterdaten stammen aus Meldungen bei Yahoo Finance und können verzögert oder unvollständig sein. Sie zeigen kein vollständiges Portfolio eines Investors.",
                      "Les données proviennent de dépôts publiés par Yahoo Finance et peuvent être retardées ou incomplètes. Ce n'est pas une vue complète du portefeuille d'un investisseur."),
    "p_news": ("Recent news", "Aktuelle Nachrichten", "Actualités récentes"),
    "p_nonews": ("No news available.", "Keine Nachrichten verfügbar.", "Aucune actualité disponible."),

    "f_header": ("Foundational metrics", "Grundlegende Kennzahlen", "Indicateurs fondamentaux"),
    "f_metric": ("Metric", "Kennzahl", "Indicateur"),
    "f_now": ("Current / TTM", "Aktuell / 12 Monate", "Actuel / 12 mois"),
    "f_avg": ("Average of available years", "Durchschnitt der verfügbaren Jahre", "Moyenne des années disponibles"),
    "f_means": ("What it tells you", "Aussage", "Ce que cela indique"),
    "f_mcap": ("Market cap", "Marktkapitalisierung", "Capitalisation boursière"),
    "f_mcap_d": ("Price to buy every share today.", "Preis, um alle Aktien heute zu kaufen.", "Prix pour acheter toutes les actions aujourd'hui."),
    "f_ev": ("Enterprise value", "Unternehmenswert (EV)", "Valeur d'entreprise (VE)"),
    "f_ev_d": ("Market cap plus debt minus cash; shows how much debt the company carries.",
               "Marktkapitalisierung plus Schulden minus Kasse; zeigt die Schuldenlast.",
               "Capitalisation plus dette moins trésorerie ; montre le poids de la dette."),
    "f_rev": ("Revenue (TTM)", "Umsatz (12 Monate)", "Chiffre d'affaires (12 mois)"),
    "f_rev_d": ("Sum of the last four reported quarters.", "Summe der letzten vier gemeldeten Quartale.", "Somme des quatre derniers trimestres publiés."),
    "f_ni": ("Net income", "Nettogewinn", "Résultat net"),
    "f_ni_d": ("Compare the last 12 months with the average: is a jump or drop sustainable?",
               "Vergleich der letzten 12 Monate mit dem Durchschnitt: Ist ein Sprung oder Rückgang nachhaltig?",
               "Compare les 12 derniers mois à la moyenne : un bond ou une baisse est-il durable ?"),
    "f_pe": ("P/E (market cap / net income)", "KGV (Marktkap. / Nettogewinn)", "PER (capitalisation / résultat net)"),
    "f_pe_d": ("A low P/E is not automatically cheap; growth matters.", "Ein niedriges KGV ist nicht automatisch günstig; Wachstum zählt.",
               "Un PER bas n'est pas forcément bon marché ; la croissance compte."),
    "f_ps": ("Price/Sales", "Kurs/Umsatz", "Cours/CA"),
    "f_ps_d": ("Best for comparing firms in the same industry.", "Am besten zum Vergleich innerhalb einer Branche.", "Idéal pour comparer des entreprises du même secteur."),
    "f_pm": ("Profit margin", "Gewinnmarge", "Marge bénéficiaire"),
    "f_pm_d": ("Share of revenue that ends up as profit.", "Anteil des Umsatzes, der als Gewinn bleibt.", "Part du chiffre d'affaires qui devient bénéfice."),
    "f_gm": ("Gross margin", "Bruttomarge", "Marge brute"),
    "f_gm_d": ("High gross margins let profit grow faster than revenue, if the moat holds.",
               "Hohe Bruttomargen lassen den Gewinn schneller wachsen als den Umsatz, wenn der Burggraben hält.",
               "Une marge brute élevée fait croître le bénéfice plus vite que le CA, si l'avantage concurrentiel tient."),
    "f_cagr": ("Revenue growth per year (CAGR, {n} yrs)", "Umsatzwachstum pro Jahr (CAGR, {n} J.)", "Croissance annuelle du CA (TCAC, {n} ans)"),
    "f_cagr_d": ("Check whether growth is organic or bought through acquisitions.", "Prüfe, ob das Wachstum organisch oder zugekauft ist.",
                 "Vérifiez si la croissance est organique ou achetée."),
    "f_fcf": ("Free cash flow", "Free Cashflow", "Flux de trésorerie libre"),
    "f_fcf_d": ("Operating cash flow minus capex; the lifeblood of the business.", "Operativer Cashflow minus Investitionen; die Lebensader des Unternehmens.",
                "Flux opérationnel moins investissements ; le sang du business."),
    "f_pfcf": ("Price / free cash flow", "Kurs / Free Cashflow", "Cours / flux de trésorerie libre"),
    "f_pfcf_d": ("Like the P/E, but based on cash instead of accounting profit.", "Wie das KGV, aber auf Cash statt Buchgewinn.",
                 "Comme le PER, mais basé sur le cash plutôt que sur le bénéfice comptable."),
    "f_dy": ("Dividend yield (trailing / forward)", "Dividendenrendite (letzte 12 M. / erwartet)", "Rendement du dividende (12 mois / prévu)"),
    "f_dy_d": ("Dividends over the last 12 months and the expected next year, based on today's price.",
               "Dividenden der letzten 12 Monate und des erwarteten nächsten Jahres, bezogen auf den heutigen Kurs.",
               "Dividendes des 12 derniers mois et de l'année à venir, sur la base du cours actuel."),
    "f_payout": ("Dividends paid / free cash flow", "Gezahlte Dividenden / Free Cashflow", "Dividendes versés / flux de trésorerie libre"),
    "f_payout_d": ("Above 50% means: make sure it stays affordable in a bad year.", "Über 50 % heißt: Prüfe, ob sie auch in einem schlechten Jahr bezahlbar bleibt.",
                   "Au-dessus de 50 % : vérifiez que c'est soutenable dans une mauvaise année."),
    "f_roic": ("Return on invested capital (ROIC)", "Kapitalrendite (ROIC)", "Rentabilité du capital investi (ROIC)"),
    "f_roic_d": ("High returns on capital deserve a premium; TTM above the average is a good sign.",
                 "Hohe Kapitalrenditen verdienen einen Aufschlag; aktuell über dem Durchschnitt ist ein gutes Zeichen.",
                 "Un fort rendement du capital mérite une prime ; un TTM supérieur à la moyenne est bon signe."),
    "f_acq": ("Net acquisitions (available years)", "Netto-Übernahmen (verfügbare Jahre)", "Acquisitions nettes (années disponibles)"),
    "f_acq_d": ("Low growth plus high acquisitions is a red flag. Compare with company size.",
                "Niedriges Wachstum plus hohe Zukäufe ist ein Warnsignal. Vergleiche mit der Unternehmensgröße.",
                "Faible croissance et acquisitions élevées : signal d'alerte. Comparez à la taille de l'entreprise."),
    "f_obs": ("Questions these numbers raise", "Fragen, die diese Zahlen aufwerfen", "Questions que ces chiffres soulèvent"),
    "o_ni_hi": ("Net income (12 months) is far above its average: is the jump sustainable or a one-time event?",
                "Der Nettogewinn (12 Monate) liegt weit über dem Durchschnitt: Ist der Sprung nachhaltig oder ein Einmaleffekt?",
                "Le résultat net (12 mois) dépasse largement sa moyenne : le bond est-il durable ou exceptionnel ?"),
    "o_ni_lo": ("Net income (12 months) is far below its average: what changed?",
                "Der Nettogewinn (12 Monate) liegt weit unter dem Durchschnitt: Was hat sich geändert?",
                "Le résultat net (12 mois) est très inférieur à sa moyenne : qu'est-ce qui a changé ?"),
    "o_ni_fcf": ("Net income is much higher than free cash flow: be careful and research why.",
                 "Der Nettogewinn liegt deutlich über dem Free Cashflow: Vorsicht, finde den Grund heraus.",
                 "Le résultat net dépasse nettement le flux de trésorerie libre : prudence, cherchez pourquoi."),
    "o_payout": ("Dividends take more than 50% of free cash flow: check affordability.",
                 "Dividenden brauchen über 50 % des Free Cashflows: Prüfe die Tragfähigkeit.",
                 "Les dividendes absorbent plus de 50 % du flux de trésorerie libre : vérifiez la soutenabilité."),
    "o_roic_up": ("ROIC is above its average: the company is using capital better over time.",
                  "Der ROIC liegt über dem Durchschnitt: Das Unternehmen nutzt sein Kapital zunehmend besser.",
                  "Le ROIC dépasse sa moyenne : l'entreprise utilise mieux son capital."),
    "o_roic_dn": ("ROIC is below its average: returns on capital are slipping.",
                  "Der ROIC liegt unter dem Durchschnitt: Die Kapitalrendite sinkt.",
                  "Le ROIC est inférieur à sa moyenne : le rendement du capital recule."),
    "o_acq": ("Slow revenue growth combined with large acquisitions suggests growth is bought, not organic.",
              "Langsames Umsatzwachstum bei hohen Zukäufen deutet auf gekauftes statt organisches Wachstum hin.",
              "Une croissance lente du CA associée à de fortes acquisitions suggère une croissance achetée."),
    "o_none": ("No notable flags from the available data.", "Keine auffälligen Hinweise in den verfügbaren Daten.",
               "Aucun signal notable dans les données disponibles."),
    "f_note": ("Yahoo Finance provides only about 4 annual and 5 quarterly reports, so 5- and 10-year averages are replaced by the average of the available years. Definitions follow the Everything Money foundational metrics. ROIC is estimated as operating income after tax divided by invested capital.",
               "Yahoo Finance liefert nur etwa 4 Jahres- und 5 Quartalsberichte; 5- und 10-Jahres-Durchschnitte werden daher durch den Durchschnitt der verfügbaren Jahre ersetzt. Die Definitionen folgen den Foundational Metrics von Everything Money. Der ROIC wird als Betriebsergebnis nach Steuern geteilt durch das investierte Kapital geschätzt.",
               "Yahoo Finance ne fournit qu'environ 4 rapports annuels et 5 trimestriels ; les moyennes sur 5 et 10 ans sont donc remplacées par la moyenne des années disponibles. Les définitions suivent les indicateurs fondamentaux d'Everything Money. Le ROIC est estimé comme le résultat d'exploitation après impôt divisé par le capital investi."),
    "f_nodata": ("No financial statements available for this stock.", "Für diese Aktie liegen keine Finanzberichte vor.",
                 "Aucun état financier disponible pour cette action."),
    "na": ("n/a", "k. A.", "n.d."),
    "reco_strong_buy": ("Strong buy", "Stark kaufen", "Achat fort"),
    "reco_buy": ("Buy", "Kaufen", "Acheter"),
    "reco_hold": ("Hold", "Halten", "Conserver"),
    "reco_underperform": ("Underperform", "Untergewichten", "Sous-performance"),
    "reco_sell": ("Sell", "Verkaufen", "Vendre"),
    "reco_strong_sell": ("Strong sell", "Stark verkaufen", "Vente forte"),
}

RECO_KEYS = {"strongbuy": "reco_strong_buy", "buy": "reco_buy", "hold": "reco_hold",
             "underperform": "reco_underperform", "sell": "reco_sell", "strongsell": "reco_strong_sell"}

FAMOUS = ["berkshire", "bridgewater", "renaissance", "soros", "pershing", "tiger global", "scion",
          "third point", "citadel", "two sigma", "appaloosa", "duquesne", "greenlight", "valueact",
          "elliott", "coatue", "baupost", "viking global", "lone pine", "d1 capital", "icahn"]


def tt(key, **kw):
    lang = st.session_state.get("lang", DEFAULT_LANG)
    s = TX[key][LANG_IDX.get(lang, 0)]
    return s.format(**kw) if kw else s


def lang_selector():
    names, codes = list(LANGS), list(LANGS.values())
    if "lang" not in st.session_state:
        st.session_state["lang"] = DEFAULT_LANG
    cur = codes.index(st.session_state["lang"]) if st.session_state["lang"] in codes else 0
    ch = st.sidebar.selectbox("🌐 Language / Sprache / Langue", names, index=cur, key="lang_select")
    st.session_state["lang"] = LANGS[ch]


def numv(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def bigfmt(x):
    x = numv(x)
    if x is None:
        return tt("na")
    for lim, suf in ((1e12, " T"), (1e9, " B"), (1e6, " M")):
        if abs(x) >= lim:
            return f"{x / lim:,.1f}{suf}"
    return f"{x:,.0f}"


def pctfmt(x, digits=1):
    x = numv(x)
    return f"{x * 100:.{digits}f}%" if x is not None else tt("na")


@st.cache_data(ttl=3600, show_spinner=False)
def get_holders(symbol):
    tk = yf.Ticker(symbol)
    out = {}
    for name in ("institutional_holders", "mutualfund_holders"):
        try:
            d = getattr(tk, name)
            out[name] = d if d is not None else pd.DataFrame()
        except Exception:
            out[name] = pd.DataFrame()
    return out


@st.cache_data(ttl=900, show_spinner=False)
def get_news(symbol):
    try:
        items = yf.Ticker(symbol).news or []
    except Exception:
        return []
    out = []
    for it in items[:8]:
        c = it.get("content") or it
        title = c.get("title")
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
               or c.get("link"))
        provider = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
        pub = c.get("pubDate") or c.get("providerPublishTime")
        if isinstance(pub, (int, float)):
            pub = dt.datetime.fromtimestamp(pub).strftime("%Y-%m-%d")
        elif isinstance(pub, str):
            pub = pub[:10]
        if title and url:
            out.append((title, url, provider, pub or ""))
    return out


def holder_table(df):
    d = df.head(10).copy()
    col = "Holder" if "Holder" in d.columns else d.columns[0]
    out = pd.DataFrame({tt("h_holder"): d[col].astype(str)})
    if "pctHeld" in d:
        out[tt("h_pct")] = (pd.to_numeric(d["pctHeld"], errors="coerce") * 100).round(2)
    if "Shares" in d:
        out[tt("h_shares")] = pd.to_numeric(d["Shares"], errors="coerce").map(lambda v: f"{v:,.0f}" if v == v else "")
    if "Value" in d:
        out[tt("h_value")] = pd.to_numeric(d["Value"], errors="coerce").map(lambda v: bigfmt(v) if v == v else "")
    if "pctChange" in d:
        out[tt("h_change")] = (pd.to_numeric(d["pctChange"], errors="coerce") * 100).round(1)
    if "Date Reported" in d:
        out[tt("h_date")] = pd.to_datetime(d["Date Reported"], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def translate_text(text):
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
    except Exception:
        st.error(tt("p_translate_err"))
        return None


def render_profile(info, symbol):
    info = info or {}
    lang = st.session_state.get("lang", DEFAULT_LANG)
    price = numv(info.get("currentPrice")) or numv(info.get("regularMarketPrice"))

    st.header(tt("p_header"))
    st.subheader(info.get("longName") or info.get("shortName") or symbol)

    st.markdown("*" + tt("p_business") + "*")
    summary = info.get("longBusinessSummary")
    if summary:
        tkey = f"tr:{symbol}:{lang}"
        st.write(st.session_state.get(tkey, summary))
        if lang != "en":
            if st.button(tt("p_translate"), key=f"trbtn:{symbol}:{lang}"):
                res = translate_text(summary)
                if res:
                    st.session_state[tkey] = res
                    st.rerun()
        else:
            st.caption(tt("p_summary_note"))
    else:
        st.write(tt("na"))

    st.markdown("*" + tt("p_facts") + "*")
    lo, hi = numv(info.get("fiftyTwoWeekLow")), numv(info.get("fiftyTwoWeekHigh"))
    rate = numv(info.get("dividendRate"))
    div = f"{rate / price * 100:.2f}%" if rate and price else tt("na")
    emp = numv(info.get("fullTimeEmployees"))
    beta = numv(info.get("beta"))
    facts = [
        (tt("p_sector"), info.get("sector") or tt("na")),
        (tt("p_industry"), info.get("industry") or tt("na")),
        (tt("p_country"), info.get("country") or tt("na")),
        (tt("p_employees"), f"{int(emp):,}" if emp else tt("na")),
        (tt("p_mcap"), bigfmt(info.get("marketCap"))),
        (tt("p_revenue"), bigfmt(info.get("totalRevenue"))),
        (tt("p_beta"), f"{beta:.2f}" if beta else tt("na")),
        (tt("p_range"), f"{lo:,.2f} - {hi:,.2f}" if lo and hi else tt("na")),
        (tt("p_div"), div),
        (tt("p_website"), info.get("website") or tt("na")),
    ]
    st.dataframe(pd.DataFrame(facts, columns=["", " "]), hide_index=True, width="stretch")

    st.markdown("*" + tt("p_metrics") + "*")
    de = numv(info.get("debtToEquity"))
    eps, feps = numv(info.get("trailingEps")), numv(info.get("forwardEps"))
    c = st.columns(4)
    c[0].metric(tt("m_gross"), pctfmt(info.get("grossMargins")))
    c[1].metric(tt("p_margin"), pctfmt(info.get("profitMargins")))
    c[2].metric(tt("m_opm"), pctfmt(info.get("operatingMargins")))
    c[3].metric(tt("m_roe"), pctfmt(info.get("returnOnEquity")))
    c = st.columns(4)
    c[0].metric(tt("m_revg"), pctfmt(info.get("revenueGrowth")))
    c[1].metric(tt("m_de"), f"{de:.0f}%" if de is not None else tt("na"))
    c[2].metric(tt("m_fcf"), bigfmt(info.get("freeCashflow")))
    c[3].metric(tt("m_eps"), f"{eps:.2f}" if eps is not None else tt("na"),
                f"{tt('m_feps')}: {feps:.2f}" if feps is not None else None, delta_color="off")

    off = info.get("companyOfficers") or []
    if off:
        st.markdown("*" + tt("p_mgmt") + "*")
        rows = [{tt("p_name"): o.get("name"), tt("p_title"): o.get("title")} for o in off[:6]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    tgt = numv(info.get("targetMeanPrice"))
    if tgt:
        st.markdown("*" + tt("p_analysts") + "*")
        c = st.columns(4)
        c[0].metric(tt("p_target"), f"{tgt:,.2f}",
                    tt("p_upside", u=(tgt / price - 1) * 100) if price else None)
        tl, th = numv(info.get("targetLowPrice")), numv(info.get("targetHighPrice"))
        c[1].metric(tt("p_target_range"), f"{tl:,.0f} - {th:,.0f}" if tl and th else tt("na"))
        reco = RECO_KEYS.get(str(info.get("recommendationKey") or "").replace("-", "").replace("_", ""))
        c[2].metric(tt("p_reco"), tt(reco) if reco else tt("na"))
        n = numv(info.get("numberOfAnalystOpinions"))
        c[3].metric(tt("p_nanalysts"), f"{int(n)}" if n else tt("na"))

    st.markdown("*" + tt("p_holders") + "*")
    ins, inst = numv(info.get("heldPercentInsiders")), numv(info.get("heldPercentInstitutions"))
    c = st.columns(2)
    c[0].metric(tt("p_insiders"), pctfmt(ins))
    c[1].metric(tt("p_inst"), pctfmt(inst))
    h = get_holders(symbol)
    inst_df, fund_df = h["institutional_holders"], h["mutualfund_holders"]
    if inst_df.empty and fund_df.empty:
        st.info(tt("p_noholders"))
    else:
        if not inst_df.empty:
            st.markdown("*" + tt("p_top_inst") + "*")
            st.dataframe(holder_table(inst_df), hide_index=True, width="stretch")
        if not fund_df.empty:
            st.markdown("*" + tt("p_top_fund") + "*")
            st.dataframe(holder_table(fund_df), hide_index=True, width="stretch")
        names = []
        for d in (inst_df, fund_df):
            if not d.empty:
                col = "Holder" if "Holder" in d.columns else d.columns[0]
                names += [x for x in d[col].astype(str) if any(f in x.lower() for f in FAMOUS)]
        names = list(dict.fromkeys(names))
        st.write(tt("p_famous", x=", ".join(names)) if names else tt("p_nofamous"))
    st.caption(tt("p_holder_note"))

    st.markdown("*" + tt("p_news") + "*")
    news = get_news(symbol)
    if news:
        for title, url, provider, pub in news:
            meta = " · ".join(x for x in (provider, pub) if x)
            st.markdown(f"- [{title}]({url})" + (f"  \n  <small>{meta}</small>" if meta else ""),
                        unsafe_allow_html=True)
    else:
        st.caption(tt("p_nonews"))


# ---------- Foundational metrics ----------
@st.cache_data(ttl=3600, show_spinner=False)
def get_statements(symbol):
    tk = yf.Ticker(symbol)
    out = {}
    for key, attr in (("inc_a", "income_stmt"), ("inc_q", "quarterly_income_stmt"),
                      ("cf_a", "cashflow"), ("cf_q", "quarterly_cashflow"),
                      ("bs_a", "balance_sheet"), ("bs_q", "quarterly_balance_sheet")):
        try:
            d = getattr(tk, attr)
            out[key] = d if d is not None else pd.DataFrame()
        except Exception:
            out[key] = pd.DataFrame()
    try:
        out["div"] = tk.dividends
    except Exception:
        out["div"] = pd.Series(dtype=float)
    return out


def pick_row(df, names):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for nm in names:
        if nm in df.index:
            s = pd.to_numeric(df.loc[nm], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index)
            return s.sort_index()
    return pd.Series(dtype=float)


def ttm_sum(s):
    return float(s.tail(4).sum()) if len(s) >= 4 else None


def avg_val(s):
    return float(s.mean()) if len(s) else None


def safe_ratio(a, b):
    return a / b if a is not None and b not in (None, 0) and b == b else None


def foundation_data(symbol, info):
    s = get_statements(symbol)
    price = numv(info.get("currentPrice")) or numv(info.get("regularMarketPrice"))
    mcap = numv(info.get("marketCap"))
    rev_q = pick_row(s["inc_q"], ["Total Revenue", "Operating Revenue"])
    ni_q = pick_row(s["inc_q"], ["Net Income", "Net Income Common Stockholders"])
    gp_q = pick_row(s["inc_q"], ["Gross Profit"])
    op_q = pick_row(s["inc_q"], ["Operating Income"])
    tax_q = pick_row(s["inc_q"], ["Tax Provision"])
    pre_q = pick_row(s["inc_q"], ["Pretax Income"])
    fcf_q = pick_row(s["cf_q"], ["Free Cash Flow"])
    dv_q = pick_row(s["cf_q"], ["Cash Dividends Paid", "Common Stock Dividend Paid"])
    rev_a = pick_row(s["inc_a"], ["Total Revenue", "Operating Revenue"])
    ni_a = pick_row(s["inc_a"], ["Net Income", "Net Income Common Stockholders"])
    op_a = pick_row(s["inc_a"], ["Operating Income"])
    tax_a = pick_row(s["inc_a"], ["Tax Provision"])
    pre_a = pick_row(s["inc_a"], ["Pretax Income"])
    fcf_a = pick_row(s["cf_a"], ["Free Cash Flow"])
    acq_a = pick_row(s["cf_a"], ["Net Business Purchase And Sale", "Purchase Of Business"])
    ic_a = pick_row(s["bs_a"], ["Invested Capital"])
    ic_q = pick_row(s["bs_q"], ["Invested Capital"])

    d = {"mcap": mcap, "ev": numv(info.get("enterpriseValue")), "years": len(ni_a)}
    d["rev"] = ttm_sum(rev_q) or numv(info.get("totalRevenue"))
    d["ni"] = ttm_sum(ni_q) or numv(info.get("netIncomeToCommon"))
    d["ni_avg"] = avg_val(ni_a)
    d["pe"], d["pe_avg"] = safe_ratio(mcap, d["ni"]), safe_ratio(mcap, d["ni_avg"])
    d["ps"] = safe_ratio(mcap, d["rev"])
    d["pm"] = safe_ratio(d["ni"], d["rev"])
    pm_y = (ni_a / rev_a).dropna() if len(ni_a) and len(rev_a) else pd.Series(dtype=float)
    d["pm_avg"] = avg_val(pm_y)
    gp, rv = ttm_sum(gp_q), ttm_sum(rev_q)
    d["gm"] = safe_ratio(gp, rv)
    if len(rev_a) >= 2 and rev_a.iloc[0] > 0 and rev_a.iloc[-1] > 0:
        n = len(rev_a) - 1
        d["cagr"], d["cagr_n"] = (rev_a.iloc[-1] / rev_a.iloc[0]) ** (1 / n) - 1, n
    else:
        d["cagr"], d["cagr_n"] = None, 0
    d["fcf"] = ttm_sum(fcf_q) or numv(info.get("freeCashflow"))
    d["fcf_avg"] = avg_val(fcf_a)
    d["pfcf"], d["pfcf_avg"] = safe_ratio(mcap, d["fcf"]), safe_ratio(mcap, d["fcf_avg"])
    div = s["div"]
    d["dy"] = None
    if div is not None and len(div) and price:
        idx = pd.DatetimeIndex(div.index)
        now = pd.Timestamp.now(tz=idx.tz) if idx.tz is not None else pd.Timestamp.now()
        d["dy"] = float(div[idx >= now - pd.Timedelta(days=365)].sum()) / price
    rate = numv(info.get("dividendRate"))
    d["dy_fwd"] = rate / price if rate and price else None
    paid = abs(ttm_sum(dv_q)) if ttm_sum(dv_q) is not None else None
    d["payout"] = safe_ratio(paid, d["fcf"]) if d["fcf"] and d["fcf"] > 0 else None

    def nopat(op, tax, pre):
        tax_rate = safe_ratio(tax, pre)
        tax_rate = 0.21 if tax_rate is None or tax_rate < 0 or tax_rate > 0.35 else tax_rate
        return op * (1 - tax_rate) if op is not None else None

    ic_now = float(ic_q.iloc[-1]) if len(ic_q) else (float(ic_a.iloc[-1]) if len(ic_a) else None)
    d["roic"] = safe_ratio(nopat(ttm_sum(op_q), ttm_sum(tax_q), ttm_sum(pre_q)), ic_now)
    vals = []
    for day_key in op_a.index:
        if day_key in ic_a.index and day_key in tax_a.index and day_key in pre_a.index:
            v = safe_ratio(nopat(float(op_a[day_key]), float(tax_a[day_key]), float(pre_a[day_key])), float(ic_a[day_key]))
            if v is not None:
                vals.append(v)
    d["roic_avg"] = float(np.mean(vals)) if vals else None
    d["acq"] = float(-acq_a.sum()) if len(acq_a) else None
    d["acq_vs_rev"] = safe_ratio(d["acq"], float(rev_a.sum())) if d["acq"] is not None and len(rev_a) else None
    d["has_data"] = any(d[k] is not None for k in ("rev", "ni", "fcf"))
    return d


def render_foundations(symbol, info):
    info = info or {}
    d = foundation_data(symbol, info)
    st.subheader(tt("f_header"))
    if not d["has_data"]:
        st.info(tt("f_nodata"))
        return

    def money(v):
        return bigfmt(v) if v is not None else tt("na")

    def mult(v):
        return f"{v:.1f}x" if v is not None and v > 0 else tt("na")

    def pc(v, dg=1):
        return f"{v * 100:.{dg}f}%" if v is not None else tt("na")

    cagr_label = tt("f_cagr", n=d["cagr_n"]) if d["cagr_n"] else tt("f_cagr", n="-")
    rows = [
        (tt("f_mcap"), money(d["mcap"]), "", tt("f_mcap_d")),
        (tt("f_ev"), money(d["ev"]), "", tt("f_ev_d")),
        (tt("f_rev"), money(d["rev"]), "", tt("f_rev_d")),
        (tt("f_ni"), money(d["ni"]), money(d["ni_avg"]), tt("f_ni_d")),
        (tt("f_pe"), mult(d["pe"]), mult(d["pe_avg"]), tt("f_pe_d")),
        (tt("f_ps"), mult(d["ps"]), "", tt("f_ps_d")),
        (tt("f_pm"), pc(d["pm"]), pc(d["pm_avg"]), tt("f_pm_d")),
        (tt("f_gm"), pc(d["gm"]), "", tt("f_gm_d")),
        (cagr_label, pc(d["cagr"]), "", tt("f_cagr_d")),
        (tt("f_fcf"), money(d["fcf"]), money(d["fcf_avg"]), tt("f_fcf_d")),
        (tt("f_pfcf"), mult(d["pfcf"]), mult(d["pfcf_avg"]), tt("f_pfcf_d")),
        (tt("f_dy"), f"{pc(d['dy'], 2)} / {pc(d['dy_fwd'], 2)}", "", tt("f_dy_d")),
        (tt("f_payout"), pc(d["payout"], 0), "", tt("f_payout_d")),
        (tt("f_roic"), pc(d["roic"]), pc(d["roic_avg"]), tt("f_roic_d")),
        (tt("f_acq"), money(d["acq"]), "", tt("f_acq_d")),
    ]
    st.dataframe(pd.DataFrame(rows, columns=[tt("f_metric"), tt("f_now"), tt("f_avg"), tt("f_means")]),
                 hide_index=True, width="stretch")

    obs = []
    if d["ni"] and d["ni_avg"] and d["ni_avg"] > 0:
        if d["ni"] > 1.5 * d["ni_avg"]:
            obs.append(tt("o_ni_hi"))
        elif d["ni"] < 0.67 * d["ni_avg"]:
            obs.append(tt("o_ni_lo"))
    if d["ni"] and d["fcf"] and d["ni"] > 1.3 * d["fcf"] > 0:
        obs.append(tt("o_ni_fcf"))
    if d["payout"] and d["payout"] > 0.5:
        obs.append(tt("o_payout"))
    if d["roic"] is not None and d["roic_avg"] is not None:
        if d["roic"] > d["roic_avg"] * 1.1:
            obs.append(tt("o_roic_up"))
        elif d["roic"] < d["roic_avg"] * 0.9:
            obs.append(tt("o_roic_dn"))
    if d["cagr"] is not None and d["cagr"] < 0.05 and d["acq_vs_rev"] and d["acq_vs_rev"] > 0.05:
        obs.append(tt("o_acq"))
    st.markdown("*" + tt("f_obs") + "*")
    for o in (obs or [tt("o_none")]):
        st.markdown("- " + o)
    st.caption(tt("f_note"))
