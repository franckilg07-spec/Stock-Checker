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
                       "Description de l'activité de Y
