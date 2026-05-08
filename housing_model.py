# -*- coding: utf-8 -*-
"""
Eksamen – Boligmodell (Applied Machine Learning, Noroff)

Funksjonalitet:
  1) Enkelt-objekt verdivurdering (regresjon + makroscena­rier)
  2) Klassifisering av prisnivå (underpriset / riktig_priset / overpriset)
  3) Segmentering av boligmarkedet (KMeans + PCA-plot)

Bruk:
  python boligmodell_valora_exam.py
"""

import io
import os
import json as _json
import time
import ssl
import logging
import re
from datetime import datetime

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import urllib3

from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ----------------- OPPSETT ----------------- #

# Skru av masete HTTPS-warnings (vi bruker verify=False i skoleprosjekt)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Tillat uverifisert SSL – ellers får vi ofte SSL-issues mot SSB / Norges Bank
try:
    _create_unverified_https_context = ssl._create_unverified_https_context  # type: ignore[attr-defined]
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context  # type: ignore[misc]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

SSB_BASE = "https://data.ssb.no/api/v0/no/table"
SSB_LANG = "no"
REQUEST_TIMEOUT = 20
RETRY_COUNT = 3
RETRY_DELAY = 5

CACHE_DIR = "ssb_cache"


# ----------------- HJELPERE ----------------- #


def format_nok(x):
    """Formater tall som pene NOK-strenger."""
    try:
        return f"{int(round(x)):,} NOK".replace(",", " ")
    except Exception:
        return str(x)


def _ensure_cache_dir():
    os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    _ensure_cache_dir()
    return os.path.join(CACHE_DIR, name)


def _load_cache(name: str):
    path = _cache_path(name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return _json.load(f)
    except Exception:
        return None


def _save_cache(name: str, data):
    path = _cache_path(name)
    try:
        with open(path, "w", encoding="utf-8") as f:
            _json.dump(data, f)
    except Exception as e:
        logging.warning(f"Kunne ikke lagre cache {name}: {e}")


def _metadata_variables(meta):
    """Henter variabelliste fra ulike SSB/PxWeb metadata-formater."""
    if not isinstance(meta, dict):
        return []
    if isinstance(meta.get("variables"), list):
        return meta["variables"]
    if isinstance(meta.get("dimensions"), list):
        return meta["dimensions"]
    if isinstance(meta.get("dimension"), dict):
        out = []
        for key, value in meta["dimension"].items():
            if isinstance(value, dict):
                item = value.copy()
                item.setdefault("code", key)
                item.setdefault("id", key)
                out.append(item)
        return out
    return []


def _http_get(url, params=None, headers=None):
    for i in range(RETRY_COUNT):
        try:
            resp = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
                verify=False,
            )
            resp.raise_for_status()
            return resp.text
        except requests.exceptions.RequestException as e:
            logging.warning(f"HTTP-feil (forsøk {i + 1}/{RETRY_COUNT}): {e}")
            if i < RETRY_COUNT - 1:
                time.sleep(RETRY_DELAY)
    logging.error(f"HTTP-forespørsel feilet etter {RETRY_COUNT} forsøk: {url}")
    return None


# ----------------- MODELLKONSTANTER ----------------- #

boligtyper_modell = ["leilighet", "rekkehus", "tomannsbolig", "enebolig"]

MODELL_TIL_SSB_BOLIGTYPE = {
    "enebolig": "Eneboliger",
    "rekkehus": "Småhus",
    "tomannsbolig": "Småhus",
    "leilighet": "Blokkleiligheter",
}

# Top 40-ish kommuner (fornuftig nivå til eksamen)
kommune_faktor = {
    # Storbyer
    "oslo": 1.12,
    "bergen": 1.18,
    "trondheim": 1.17,
    "stavanger": 1.14,
    "tromsø": 1.12,
    # Regionbyer
    "bærum": 1.28,
    "asker": 1.22,
    "drammen": 1.12,
    "kristiansand": 1.10,
    "fredrikstad": 1.05,
    "sandnes": 1.10,
    "sarpsborg": 0.94,
    "haugesund": 1.03,
    "tønsberg": 1.08,
    "moss": 1.04,
    "sandefjord": 1.06,
    "larvik": 1.03,
    "porsgrunn": 1.02,
    "skien": 1.02,
    "bodø": 1.10,
    # Mindre byer / viktige steder
    "ålesund": 1.06,
    "molde": 1.04,
    "kristiansund": 1.02,
    "sogndal": 1.00,
    "hamar": 1.05,
    "gjøvik": 1.02,
    "lillehammer": 1.03,
    "stjørdal": 1.03,
    "levanger": 1.01,
    "verdal": 1.00,
    "harstad": 1.02,
    "arendal": 1.03,
    "grimstad": 1.02,
    "alta": 1.04,
    "horten": 1.04,
    "holmestrand": 1.03,
    "lillestrøm": 1.12,
    "nordre follo": 1.14,
    "askøy": 1.05,
    "alver": 1.03,
}

kommune_storrelse = {
    # Storbyer
    "oslo": "storby",
    "bergen": "storby",
    "trondheim": "storby",
    "stavanger": "storby",
    "tromsø": "storby",
    # Mellomstore
    "bærum": "mellomstor",
    "asker": "mellomstor",
    "drammen": "mellomstor",
    "kristiansand": "mellomstor",
    "fredrikstad": "mellomstor",
    "sandnes": "mellomstor",
    "sarpsborg": "mellomstor",
    "haugesund": "mellomstor",
    "tønsberg": "mellomstor",
    "moss": "mellomstor",
    "sandefjord": "mellomstor",
    "larvik": "mellomstor",
    "porsgrunn": "mellomstor",
    "skien": "mellomstor",
    "bodø": "mellomstor",
    # Mindre byer
    "ålesund": "liten_by",
    "molde": "liten_by",
    "kristiansund": "liten_by",
    "sogndal": "liten_by",
    "hamar": "liten_by",
    "gjøvik": "liten_by",
    "lillehammer": "liten_by",
    "stjørdal": "liten_by",
    "levanger": "liten_by",
    "verdal": "liten_by",
    "harstad": "liten_by",
    "arendal": "liten_by",
    "grimstad": "liten_by",
    "alta": "liten_by",
    "horten": "liten_by",
    "holmestrand": "liten_by",
    "lillestrøm": "liten_by",
    "nordre follo": "liten_by",
    "askøy": "liten_by",
    "alver": "liten_by",
}

omradetype_faktor = {
    "sentrum_kjerne": 1.15,
    "indre_by": 1.08,
    "normal_bydel": 1.00,
    "forstad": 0.95,
    "landlig": 0.90,
}

omradetype_meta = {
    "sentrum_kjerne": {"avstand": 0.5, "skole": 1.05, "tetthet": 1.3},
    "indre_by": {"avstand": 2.0, "skole": 1.05, "tetthet": 1.15},
    "normal_bydel": {"avstand": 5.0, "skole": 1.00, "tetthet": 1.0},
    "forstad": {"avstand": 8.0, "skole": 0.98, "tetthet": 0.85},
    "landlig": {"avstand": 15.0, "skole": 0.95, "tetthet": 0.70},
}

avstand_profiler = {
    "storby": {
        "sentrum_kjerne": 1.0,
        "indre_by": 3.0,
        "normal_bydel": 7.0,
        "forstad": 12.0,
        "landlig": 25.0,
    },
    "mellomstor": {
        "sentrum_kjerne": 0.7,
        "indre_by": 2.0,
        "normal_bydel": 5.0,
        "forstad": 9.0,
        "landlig": 18.0,
    },
    "liten_by": {
        "sentrum_kjerne": 0.5,
        "indre_by": 1.5,
        "normal_bydel": 4.0,
        "forstad": 7.0,
        "landlig": 15.0,
    },
    "spredt": {
        "sentrum_kjerne": 0.3,
        "indre_by": 1.0,
        "normal_bydel": 3.0,
        "forstad": 6.0,
        "landlig": 20.0,
    },
}

omradetype_alias = {
    # Sarpsborg-området
    "tune": "forstad", "greåker": "forstad", "yven": "forstad", "alvim": "forstad",
    "hafslund": "forstad", "klavestadhaugen": "normal_bydel",
    "sentrum": "sentrum_kjerne", "sarpsborg sentrum": "sentrum_kjerne",
    "lande": "indre_by", "grålum": "normal_bydel", "kulås": "indre_by",

    # Oslo-områder / bydeler
    "frogner": "indre_by", "majorstuen": "indre_by", "majorstua": "indre_by",
    "fagerborg": "indre_by", "st. hanshaugen": "indre_by", "st hanshaugen": "indre_by",
    "bislett": "indre_by", "grünerløkka": "indre_by", "grunerløkka": "indre_by",
    "sagene": "indre_by", "torshov": "indre_by", "aker brygge": "sentrum_kjerne",
    "tjuvholmen": "sentrum_kjerne", "bjørvika": "sentrum_kjerne", "barcode": "sentrum_kjerne",
    "vika": "sentrum_kjerne", "sentrum oslo": "sentrum_kjerne",
    "gamle oslo": "normal_bydel", "bjølsen": "normal_bydel", "ensjø": "normal_bydel",
    "helsfyr": "normal_bydel", "nordstrand": "normal_bydel", "skøyen": "indre_by",
    "grefsen": "normal_bydel", "kjelsås": "forstad",
    "bøler": "forstad", "østensjø": "forstad", "mortensrud": "forstad",
    "grorud": "forstad", "furuset": "forstad", "stovner": "forstad",

    # Generelle alias
    "indre by": "indre_by", "inner city": "indre_by", "normal bydel": "normal_bydel",
    "sentrum kjerne": "sentrum_kjerne", "by": "indre_by", "city": "sentrum_kjerne",
    "downtown": "sentrum_kjerne", "sentrumskjerne": "sentrum_kjerne",
    "forstadsområde": "forstad", "landsby": "landlig", "landlig område": "landlig",
}

nabolag_faktor = {
    "aker brygge": 1.35, "tjuvholmen": 1.38, "frogner": 1.22,
    "majorstuen": 1.18, "majorstua": 1.18, "fagerborg": 1.03,
    "st. hanshaugen": 1.12, "st hanshaugen": 1.12, "bislett": 1.10,
    "grünerløkka": 1.08, "grunerløkka": 1.08, "sagene": 1.04,
    "torshov": 1.03, "bjørvika": 1.26, "barcode": 1.28,
    "vika": 1.22, "skøyen": 1.16, "gamle oslo": 0.98,
    "bjølsen": 1.00, "ensjø": 0.96, "helsfyr": 0.94,
    "nordstrand": 1.05, "grefsen": 1.03, "kjelsås": 1.00,
    "bøler": 0.88, "østensjø": 0.90, "mortensrud": 0.82,
    "grorud": 0.80, "furuset": 0.78, "stovner": 0.76,
    "grålum": 1.03, "lande": 1.00, "kulås": 1.04,
    "sentrum": 0.98, "sarpsborg sentrum": 0.98, "tune": 0.96,
    "greåker": 0.92, "yven": 0.94, "hafslund": 0.95,
    "klavestadhaugen": 0.93,
}

nabolag_kvmpris = {
    # Oslo - lokale fallback kvm-priser for leiligheter.
    # Brukes fordi snittpris per kvm varierer kraftig mellom nabolag/bydeler.
    "aker brygge": 135000, "tjuvholmen": 140000, "frogner": 122000,
    "majorstuen": 120000, "majorstua": 120000, "fagerborg": 108000,
    "st. hanshaugen": 112000, "st hanshaugen": 112000, "bislett": 110000,
    "grünerløkka": 108000, "grunerløkka": 108000, "sagene": 104000,
    "torshov": 103000, "bjørvika": 128000, "barcode": 130000,
    "vika": 124000, "skøyen": 116000, "gamle oslo": 98000,
    "bjølsen": 100000, "ensjø": 96000, "helsfyr": 94000,
    "nordstrand": 105000, "grefsen": 103000, "kjelsås": 100000,
    "bøler": 88000, "østensjø": 90000, "mortensrud": 82000,
    "grorud": 80000, "furuset": 78000, "stovner": 76000,
}

tomttype_faktor = {
    "ingen_tomt": 0.96,
    "hageflekk": 0.98,
    "rekke_tomt": 1.00,
    "normal_tomt": 1.04,
    "stor_tomt": 1.08,
    "premium_tomt": 1.14,
}

tomttype_alias = {
    "ingen": "ingen_tomt",
    "leilighet": "ingen_tomt",
    "hageflekk": "hageflekk",
    "liten hage": "hageflekk",
    "liten_tomt": "hageflekk",
    "rekke": "rekke_tomt",
    "rekkehus": "rekke_tomt",
    "enebolig i rekke": "rekke_tomt",
    "kjedet enebolig": "rekke_tomt",
    "tomannsbolig": "rekke_tomt",
    "normal": "normal_tomt",
    "vanlig": "normal_tomt",
    "normal tomt": "normal_tomt",
    "stor": "stor_tomt",
    "stor tomt": "stor_tomt",
    "premium": "premium_tomt",
    "utsikt": "premium_tomt",
    "utsiktstomt": "premium_tomt",
}

DEFAULT_MAKRO = {
    "styringsrente_prosent": 4.0,
    "kpi_ate_yoy_prosent": 2.0,
    "aku_rate_prosent": 4.0,
}

fallback_kvmpris = {
    "Østfold": {"leilighet": 50000, "rekkehus": 44000, "tomannsbolig": 43000, "enebolig": 43000},
    "østfold": {"leilighet": 50000, "rekkehus": 44000, "tomannsbolig": 43000, "enebolig": 43000},
    "Viken": {"leilighet": 65000, "rekkehus": 55000, "tomannsbolig": 54000, "enebolig": 52000},
    "Oslo": {"leilighet": 85000, "rekkehus": 76000, "tomannsbolig": 74000, "enebolig": 72000},
    "oslo": {"leilighet": 85000, "rekkehus": 76000, "tomannsbolig": 74000, "enebolig": 72000},
    "Innlandet": {"leilighet": 45000, "rekkehus": 42000, "tomannsbolig": 41000, "enebolig": 39000},
    "Vestfold og Telemark": {"leilighet": 52000, "rekkehus": 47000, "tomannsbolig": 46000, "enebolig": 44000},
    "Agder": {"leilighet": 52000, "rekkehus": 47000, "tomannsbolig": 46000, "enebolig": 44000},
    "Rogaland": {"leilighet": 60000, "rekkehus": 54000, "tomannsbolig": 53000, "enebolig": 51000},
    "Vestland": {"leilighet": 62000, "rekkehus": 55000, "tomannsbolig": 54000, "enebolig": 52000},
    "Møre og Romsdal": {"leilighet": 50000, "rekkehus": 46000, "tomannsbolig": 45000, "enebolig": 43000},
    "Trøndelag": {"leilighet": 55000, "rekkehus": 50000, "tomannsbolig": 49000, "enebolig": 47000},
    "Nordland": {"leilighet": 47000, "rekkehus": 43000, "tomannsbolig": 42000, "enebolig": 40000},
    "Troms og Finnmark": {"leilighet": 48000, "rekkehus": 44000, "tomannsbolig": 43000, "enebolig": 41000},
}


def _fallback_kvmpris(fylke_navn, boligtype_modell):
    fylke_key = (fylke_navn or "").strip()
    fylke_dict = (
            fallback_kvmpris.get(fylke_key)
            or fallback_kvmpris.get(fylke_key.title())
            or fallback_kvmpris.get(fylke_key.capitalize())
    )
    if fylke_dict and boligtype_modell in fylke_dict:
        logging.info(
            f"Bruker fallback_kvmpris for {fylke_navn}/{boligtype_modell}: {fylke_dict[boligtype_modell]}"
        )
        return fylke_dict[boligtype_modell]

    if boligtype_modell == "leilighet":
        return 55000
    elif boligtype_modell == "rekkehus":
        return 48000
    elif boligtype_modell == "tomannsbolig":
        return 47000
    else:
        return 45000


def beregn_avstand_km(kommune, omradetype):
    komm = (kommune or "").lower().strip()
    storrelse = kommune_storrelse.get(komm, "spredt")
    profil = avstand_profiler.get(storrelse, avstand_profiler["spredt"])
    meta = omradetype_meta.get(omradetype, {})
    base = profil.get(omradetype, meta.get("avstand", 5.0))
    return base


# ----------------- PXWEB-HJELPERE (SSB) ----------------- #

def ssb_metadata(tabell_id):
    """
    Henter metadata fra SSB PxWeb v1.
    URL-format: GET https://data.ssb.no/api/v0/no/table/{tabell_id}
    """
    url = f"{SSB_BASE}/{tabell_id}"
    txt = _http_get(url, params={"lang": SSB_LANG})
    if not txt:
        return None
    try:
        return _json.loads(txt)
    except _json.JSONDecodeError:
        logging.error("Klarte ikke å parse SSB metadata JSON.")
        return None


def ssb_csv(tabell_id, value_filters=None):
    """
    Henter CSV-data fra SSB PxWeb v1.
    Wildcard-filter bruker filter="all" med tom values-liste.
    """
    url = f"{SSB_BASE}/{tabell_id}"
    query_list = []
    if value_filters:
        for var_id, codes in value_filters.items():
            if codes == "*":
                query_list.append({"code": var_id, "selection": {"filter": "all", "values": []}})
            else:
                query_list.append({"code": var_id, "selection": {"filter": "item", "values": codes}})
    body = {"query": query_list, "response": {"format": "csv"}}
    for i in range(RETRY_COUNT):
        try:
            resp = requests.post(
                url,
                data=_json.dumps(body),
                headers={"content-type": "application/json"},
                timeout=REQUEST_TIMEOUT,
                verify=False,
            )
            resp.raise_for_status()

            # SSB kan returnere CSV med enten semikolon eller komma som separator.
            # sep=None med python-engine prøver å tolke separator automatisk.
            df = pd.read_csv(io.StringIO(resp.text), sep=None, engine="python")
            if df.shape[1] == 1:
                # Ekstra fallback hvis autodetect bommer.
                for sep in [";", ",", "\t"]:
                    test_df = pd.read_csv(io.StringIO(resp.text), sep=sep, engine="python")
                    if test_df.shape[1] > df.shape[1]:
                        df = test_df
                        break
            return df
        except requests.exceptions.RequestException as e:
            logging.warning(f"SSB CSV-feil (forsøk {i + 1}/{RETRY_COUNT}): {e}")
            if i < RETRY_COUNT - 1:
                time.sleep(RETRY_DELAY)
    logging.error(f"SSB CSV-forespørsel feilet etter {RETRY_COUNT} forsøk: tabell {tabell_id}")
    return pd.DataFrame()


def _finn_var_id(meta, mønster, foretrekk_ids=None):
    """Finn variabel-id i SSB metadata. Søker i code/id/variable/label/text/name."""
    variables = _metadata_variables(meta)
    if not variables:
        logging.warning(
            f"SSB metadata hadde ingen variabelliste. Toppnøkler: "
            f"{list(meta.keys()) if isinstance(meta, dict) else type(meta)}"
        )
        return None

    if isinstance(mønster, str):
        søkeord = [mønster.lower()]
    else:
        søkeord = [str(m).lower() for m in mønster]

    kandidater = []
    for var in variables:
        code = str(var.get("code") or var.get("id") or var.get("variable") or "")
        label = str(var.get("label") or var.get("text") or var.get("name") or "")
        combined = f"{code} {label}".lower()
        if any(ord_ in combined for ord_ in søkeord):
            kandidater.append(code)

    if foretrekk_ids:
        for cid in foretrekk_ids:
            if cid in kandidater:
                return cid

    if kandidater:
        return kandidater[0]

    tilgjengelige = [
        (
            str(v.get("code") or v.get("id") or v.get("variable") or ""),
            str(v.get("label") or v.get("text") or v.get("name") or ""),
        )
        for v in variables
    ]
    logging.warning(
        f"Fant ikke variabel for søkeord={søkeord}. Tilgjengelige variabler: {tilgjengelige}"
    )
    return None


def _finn_kode_etter_etikett(meta, var_id, eksakt_etikett=None, inneholder_etikett=None):
    """Finn kode for en verdi i SSB metadata. Støtter values/valueTexts og category/index/label."""
    variables = _metadata_variables(meta)
    if not variables:
        return None

    var = next(
        (
            v for v in variables
            if str(v.get("code") or v.get("id") or v.get("variable") or "") == str(var_id)
        ),
        None,
    )
    if not var:
        return None

    labels = {}
    raw_values = var.get("values", [])
    raw_texts = var.get("valueTexts") or var.get("labels") or []

    if isinstance(raw_values, list) and raw_values:
        if isinstance(raw_values[0], dict):
            for item in raw_values:
                code = str(item.get("code") or item.get("id") or item.get("value") or "")
                text = str(item.get("label") or item.get("text") or item.get("name") or code)
                if code:
                    labels[code] = text
        else:
            for i, code in enumerate(raw_values):
                code = str(code)
                text = str(raw_texts[i]) if i < len(raw_texts) else code
                labels[code] = text

    category = var.get("category")
    if isinstance(category, dict):
        index = category.get("index", {})
        label_dict = category.get("label", {})
        if isinstance(index, dict):
            for code in index.keys():
                labels[str(code)] = str(label_dict.get(code, code)) if isinstance(label_dict, dict) else str(code)

    if not labels:
        logging.warning(f"Fant ingen verdikoder for variabel {var_id}.")
        return None

    if eksakt_etikett:
        mål = str(eksakt_etikett).strip().lower()
        for code, text in labels.items():
            txt = str(text).strip().lower()
            if txt == mål or txt.startswith(mål + " ") or txt.startswith(mål + " -"):
                return code

    if inneholder_etikett:
        if isinstance(inneholder_etikett, str):
            ord_liste = [inneholder_etikett.lower()]
        else:
            ord_liste = [str(w).lower() for w in inneholder_etikett]
        for code, text in labels.items():
            lt = str(text).lower()
            if all(w in lt for w in ord_liste):
                return code

    logging.warning(
        f"Fant ikke kode i variabel {var_id}. "
        f"eksakt={eksakt_etikett}, inneholder={inneholder_etikett}. "
        f"Tilgjengelige eksempelverdier: {list(labels.items())[:15]}"
    )
    return None


def _safe_last_number(value):
    """Henter siste realistiske tall fra en tekstverdi."""
    if pd.isna(value):
        return None
    text = str(value).replace("\xa0", " ").replace(",", ".")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    candidates = []
    for n in numbers:
        try:
            val = float(n)
            if val >= 100:
                candidates.append(val)
        except ValueError:
            continue
    return candidates[-1] if candidates else None


def _extract_best_number_from_csv_text(csv_text, min_value=1000):
    """Leser rå CSV-tekst fra SSB og henter siste realistiske tall."""
    if not csv_text:
        return None
    text = str(csv_text).replace("\xa0", " ").replace(",", ".")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    candidates = []
    for n in numbers:
        try:
            val = float(n)
            if val >= min_value:
                candidates.append(val)
        except ValueError:
            continue
    return candidates[-1] if candidates else None


# ----------------- MAKRODATA ----------------- #

def hent_kpi_ate_yoy():
    tabell_id = "08779"
    meta = ssb_metadata(tabell_id)
    if not meta:
        return None

    tid_id = _finn_var_id(meta, ["kvartal", "tid", "time"])
    innhold_id = _finn_var_id(meta, ["innhold", "statistikkvariabel", "contents"], foretrekk_ids=["ContentsCode"])
    konsumgruppe_id = _finn_var_id(meta, ["konsumgruppe", "konsum", "consumption", "varegruppe"])
    if not (tid_id and innhold_id and konsumgruppe_id):
        logging.warning("Fant ikke tid/innhold/konsumgruppe i KPI-tabell.")
        return None

    innhold_kode = _finn_kode_etter_etikett(meta, innhold_id, eksakt_etikett="Indeks, 2015=100")
    kpi_ate_kode = _finn_kode_etter_etikett(meta, konsumgruppe_id,
                                            inneholder_etikett="kpi-ate") or _finn_kode_etter_etikett(meta,
                                                                                                      konsumgruppe_id,
                                                                                                      inneholder_etikett=[
                                                                                                          "kpi", "ate"])
    if not (innhold_kode and kpi_ate_kode):
        logging.warning("Fant ikke koder for KPI-ATE i SSB.")
        return None

    df = ssb_csv(
        tabell_id,
        {tid_id: "*", innhold_id: [innhold_kode], konsumgruppe_id: [kpi_ate_kode]},
    )
    if df.empty:
        return None

    siste_kol = df.columns[-1]
    df = df.rename(columns={siste_kol: "indeks"})
    df["indeks"] = pd.to_numeric(
        df["indeks"].astype(str).str.replace(",", "."), errors="coerce"
    )
    if df["indeks"].isna().all():
        raw_values = df.astype(str).agg(".".join, axis=1)
        df["indeks"] = raw_values.apply(_safe_last_number)
    df = df.dropna(subset=["indeks"])

    # KPI-ATE år/år skal være prosentendring fra samme periode året før,
    # ikke differanse fra indeksbasen 2015=100.
    if len(df) < 5:
        logging.warning("For få KPI-observasjoner til år/år-beregning.")
        return None

    siste = float(df.iloc[-1]["indeks"])
    samme_periode_i_fjor = float(df.iloc[-5]["indeks"])  # kvartalsdata: 4 kvartaler tilbake
    if samme_periode_i_fjor <= 0:
        return None

    yoy = round(((siste / samme_periode_i_fjor) - 1) * 100, 2)
    return {"kpi_ate_yoy_prosent": yoy}


def hent_arbeidsledighet_aku():
    tabell_id = "12792"
    meta = ssb_metadata(tabell_id)
    if not meta:
        return None

    tid_id = _finn_var_id(meta, ["kvartal", "tid", "time"])
    kjonn_id = _finn_var_id(meta, ["kjønn", "kjonn", "sex"])
    innhold_id = _finn_var_id(meta, ["innhold", "statistikkvariabel", "contents"], foretrekk_ids=["ContentsCode"])
    if not (tid_id and kjonn_id and innhold_id):
        logging.warning("Fant ikke tid/kjønn/innhold i AKU-tabell.")
        return None

    kjonn_kode = _finn_kode_etter_etikett(meta, kjonn_id, eksakt_etikett="Begge kjønn")
    innhold_kode = _finn_kode_etter_etikett(
        meta,
        innhold_id,
        inneholder_etikett=["arbeidsledige i prosent av arbeidsstyrken"],
    )
    if not (kjonn_kode and innhold_kode):
        logging.warning("Fant ikke AKU-innholdskode.")
        return None

    df = ssb_csv(
        tabell_id,
        {
            tid_id: "*",
            kjonn_id: [kjonn_kode],
            innhold_id: [innhold_kode],
        },
    )
    if df.empty:
        return None

    siste_kol = df.columns[-1]
    df = df.rename(columns={siste_kol: "verdi"})
    df["verdi"] = pd.to_numeric(
        df["verdi"].astype(str).str.replace(",", "."),
        errors="coerce",
    )
    if df["verdi"].isna().all():
        raw_values = df.astype(str).agg(".".join, axis=1)
        df["verdi"] = raw_values.apply(_safe_last_number)
    df = df.dropna(subset=["verdi"])
    if df.empty:
        return None
    siste = float(df.iloc[-1]["verdi"])
    return {"aku_rate_prosent": round(siste, 2)}


def hent_styringsrente_nb():
    """Bruk stabil default for styringsrente for å unngå død/ustabil Norges Bank-URL."""
    logging.info("Bruker DEFAULT_MAKRO for styringsrente.")
    return {"styringsrente_prosent": DEFAULT_MAKRO["styringsrente_prosent"]}


def hent_makrodata(bruk_kun_cache=False, max_cache_age_dager=7):
    cache_name = "makrodata.json"
    cache = _load_cache(cache_name)
    if cache and "data" in cache and "timestamp" in cache:
        try:
            ts = datetime.fromisoformat(cache["timestamp"])
            alder = (datetime.now() - ts).days
            if alder <= max_cache_age_dager:
                logging.info("Bruker makrodata fra cache.")
                full = DEFAULT_MAKRO.copy()
                full.update(cache["data"])
                return full
        except Exception:
            pass

    if bruk_kun_cache:
        logging.info("bruk_kun_cache=True og ingen gyldig cache – bruker DEFAULT_MAKRO.")
        return DEFAULT_MAKRO.copy()

    makro = {}
    r = hent_styringsrente_nb()
    if r:
        makro.update(r)
    k = hent_kpi_ate_yoy()
    if k:
        makro.update(k)
    a = hent_arbeidsledighet_aku()
    if a:
        makro.update(a)

    full = DEFAULT_MAKRO.copy()
    full.update(makro)

    if makro:
        try:
            _save_cache(
                cache_name,
                {"timestamp": datetime.now().isoformat(), "data": makro},
            )
            logging.info("Makrodata lagret til cache.")
        except Exception as e:
            logging.warning(f"Kunne ikke cache makrodata: {e}")

    return full


# ----------------- KVM-PRIS PR. FYLKE (SSB 06035) ----------------- #

def hent_kvmpris_selveier(fylke_navn, boligtype_modell, bruk_kun_cache=False):
    cache_name = "kvmpris_06035.json"
    cache = _load_cache(cache_name) or {}
    key = f"{fylke_navn}|{boligtype_modell}"

    if key in cache:
        logging.info(f"Kvm-pris fra cache for {key}: {cache[key]}")
        return cache[key]

    if bruk_kun_cache:
        logging.info(
            f"Kvm-pris: bruk_kun_cache=True og ingen cache for {key}. Bruker fallback."
        )
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    tabell_id = "06035"
    meta = ssb_metadata(tabell_id)
    if not meta:
        logging.warning("Ingen metadata fra SSB for 06035 – bruker fallback.")
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    region_id = _finn_var_id(meta, ["region", "område", "fylke"])
    innhold_id = _finn_var_id(meta, ["innhold", "statistikkvariabel", "contents"], foretrekk_ids=["ContentsCode"])
    boligtype_id = _finn_var_id(meta, ["boligtype", "bygningstype", "type"])
    if not (region_id and innhold_id and boligtype_id):
        logging.warning("Fant ikke dimensjoner (region/innhold/boligtype) i 06035.")
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    innhold_kode = _finn_kode_etter_etikett(
        meta,
        innhold_id,
        eksakt_etikett="Gjennomsnittlig kvadratmeterpris (kr)",
    ) or _finn_kode_etter_etikett(
        meta,
        innhold_id,
        inneholder_etikett="kvadratmeterpris",
    )
    if not innhold_kode:
        logging.warning("Fant ikke 'Gjennomsnittlig kvadratmeterpris (kr)' i 06035.")
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    region_sok = str(fylke_navn).strip()
    region_kode = _finn_kode_etter_etikett(meta, region_id, eksakt_etikett=region_sok)
    if not region_kode:
        region_kode = _finn_kode_etter_etikett(
            meta,
            region_id,
            inneholder_etikett=region_sok,
        )
    if not region_kode:
        logging.warning(f"Fant ikke regionkode for '{fylke_navn}' i 06035.")
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    ssb_boligtype_label = MODELL_TIL_SSB_BOLIGTYPE.get(boligtype_modell, "Enebolig")
    boligtype_kode = _finn_kode_etter_etikett(
        meta,
        boligtype_id,
        eksakt_etikett=ssb_boligtype_label,
    )
    if not boligtype_kode:
        boligtype_kode = _finn_kode_etter_etikett(
            meta,
            boligtype_id,
            inneholder_etikett=ssb_boligtype_label.split(),
        )
    if not boligtype_kode:
        logging.warning(f"Fant ikke boligtypekode for '{ssb_boligtype_label}' i 06035.")
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    query_filters = {
        region_id: [region_kode],
        boligtype_id: [boligtype_kode],
        innhold_id: [innhold_kode],
    }

    df = ssb_csv(tabell_id, query_filters)
    if df.empty:
        logging.warning(
            f"Ingen data fra SSB for {fylke_navn} / {ssb_boligtype_label} – fallback."
        )
        return _fallback_kvmpris(fylke_navn, boligtype_modell)

    siste_kol = df.columns[-1]
    raw_df = df.copy()
    df = df.rename(columns={siste_kol: "kvmpris"})
    df["kvmpris"] = pd.to_numeric(
        df["kvmpris"].astype(str).str.replace(",", "."),
        errors="coerce",
    )

    if df["kvmpris"].isna().all():
        logging.warning("SSB CSV ble ikke tolket som rene kolonner. Prøver å hente siste tall fra pandas-raden.")
        raw_values = raw_df.apply(lambda row: ".".join(map(str, row.to_list())), axis=1)
        df["kvmpris"] = raw_values.apply(_safe_last_number)

    df = df.dropna(subset=["kvmpris"])

    if df.empty:
        logging.warning("Pandas klarte ikke hente numerisk kvmpris. Prøver rå SSB CSV-tekst direkte.")
        url = f"{SSB_BASE}/{tabell_id}"
        query_list = [
            {"code": var_id, "selection": {"filter": "item", "values": codes}}
            for var_id, codes in query_filters.items()
        ]
        body = {"query": query_list, "response": {"format": "csv"}}
        try:
            resp = requests.post(
                url,
                data=_json.dumps(body),
                headers={"content-type": "application/json"},
                timeout=REQUEST_TIMEOUT,
                verify=False,
            )
            resp.raise_for_status()
            pris_from_text = _extract_best_number_from_csv_text(resp.text, min_value=1000)
            if pris_from_text:
                pris = float(pris_from_text)
            else:
                logging.warning(
                    f"Fant ingen numerisk kvmpris fra rå SSB CSV for {fylke_navn} / {ssb_boligtype_label} – fallback."
                )
                return _fallback_kvmpris(fylke_navn, boligtype_modell)
        except Exception as e:
            logging.warning(f"Klarte ikke hente rå SSB CSV direkte: {e}")
            return _fallback_kvmpris(fylke_navn, boligtype_modell)
    else:
        pris = float(df.iloc[-1]["kvmpris"])
    logging.info(
        f"Kvm-pris SSB 06035: fylke={fylke_navn}, type={boligtype_modell}, pris={pris}"
    )

    cache[key] = pris
    _save_cache(cache_name, cache)
    return pris


# ----------------- NYBYGG & MAKRO-MULTIPLIKATORER ----------------- #

def nybygg_multiplier(byggeår, renoveringsaar, bra=None, er_nybygg=False):
    """
    Nybygg-logikk:
    - Hvis bruker sier at objektet er nybygg/prosjektbolig, legges utvikler-/nybyggpremium på.
    - Hvis ikke, brukes kun moderat nesten-ny-effekt basert på alder.
    - Små nybygg får ekstra premium fordi kr/kvm ofte er høyere.
    """
    nå = datetime.now().year
    alder = max(0, nå - int(byggeår))

    if er_nybygg:
        if alder <= 1:
            base = 1.30
        elif alder <= 3:
            base = 1.22
        else:
            base = 1.15
        if bra:
            if bra < 50:
                base *= 1.10
            elif bra < 70:
                base *= 1.05
        return min(base, 1.45)

    if alder <= 3:
        base = 1.08
    elif alder <= 10:
        base = 1.04
    else:
        base = 1.00

    if byggeår < (nå - 20) and renoveringsaar and renoveringsaar >= (nå - 5):
        base *= 1.05
    return min(base, 1.15)


def tg_multiplier(tg_verdi):
    """
    Tilstandsgrad (TG0–TG3), der 3 er topp stand, 0 er dårlig.
    """
    tg = max(0.0, min(3.0, float(tg_verdi)))
    return 0.90 + (tg * 0.05)  # 0 -> 0.90, 3 -> 1.05


def tomt_kvalitet_multiplier(tomt_kvalitet):
    """
    Tomtekvalitet (0–5): 0 = midt i feltet, 5 = premium utsiktstomt.
    """
    t = max(0.0, min(5.0, float(tomt_kvalitet)))
    return 1.00 + (t * 0.03)  # 0 -> 1.00, 5 -> 1.15


def oppussing_multiplier(nivaa):
    """Fleksibelt oppussingsnivå."""
    mapping = {
        "ingen": 0.95,
        "vedlikeholdt": 1.00,
        "oppgradert": 1.05,
        "totalrenovert": 1.10,
    }
    return mapping.get(str(nivaa).lower(), 1.00)


# ----------------- ELDRE BYGG MULTIPLIKATOR ----------------- #

def eldre_bygg_multiplier(byggeår, renoveringsaar, oppussing_nivaa):
    """
    Justerer eldre boliger som ligger utenfor treningsdataenes normale byggeår.
    Gamle bygårder kan være attraktive, men uten større renovering bør de ikke prises som moderne standard.
    """
    try:
        år = int(byggeår)
    except Exception:
        return 1.0

    try:
        reno = int(renoveringsaar or 0)
    except Exception:
        reno = 0

    nivå = str(oppussing_nivaa or "vedlikeholdt").lower().strip()
    nylig_renovert = reno >= datetime.now().year - 10

    # Førkrigsbygg uten modernisering får tydelig rabatt.
    # Attraktive bygårder kan fortsatt være dyre,
    # men standard og vedlikehold betyr enormt mye.

    if år < 1890:
        if nivå == "ingen" and not nylig_renovert:
            return 0.78
        if nivå == "vedlikeholdt" and not nylig_renovert:
            return 0.84
        if nivå == "oppgradert":
            return 0.93
        if nivå == "totalrenovert" or nylig_renovert:
            return 1.00

    if år < 1915:
        if nivå == "ingen" and not nylig_renovert:
            return 0.82
        if nivå == "vedlikeholdt" and not nylig_renovert:
            return 0.88
        if nivå == "oppgradert":
            return 0.95
        if nivå == "totalrenovert" or nylig_renovert:
            return 1.01

    if år < 1945:
        if nivå == "ingen" and not nylig_renovert:
            return 0.88
        if nivå == "vedlikeholdt" and not nylig_renovert:
            return 0.93
        if nivå == "oppgradert":
            return 0.98
        if nivå == "totalrenovert" or nylig_renovert:
            return 1.02

    return 1.0


def makro_multiplier(makrodata, stress=None):
    styring = makrodata.get("styringsrente_prosent", 4.0)
    inflasjon = makrodata.get("kpi_ate_yoy_prosent", 2.0)
    aku = makrodata.get("aku_rate_prosent", 4.0)

    if stress == "lav_rente":
        styring = max(0.5, styring - 2.0)
    elif stress == "høy_rente":
        styring += 2.0
        aku += 1.0

    rente_effekt = 1 - ((styring - 2.0) * 0.05)
    inflasjon_effekt = 1 + ((inflasjon - 2.5) * 0.08)
    aku_effekt = 1 - ((aku - 4.0) * 0.03)

    return rente_effekt * inflasjon_effekt * aku_effekt


# ----------------- SIMULERING AV MARKED ----------------- #

def simulering(antall_boliger=60000, fylke="Viken"):
    np.random.seed(42)

    boligtyper = boligtyper_modell
    boligtype_fordeling = [0.3, 0.25, 0.05, 0.4]

    kvm_pris_per_type = {}
    for bt in boligtyper:
        p = hent_kvmpris_selveier(fylke, bt, bruk_kun_cache=False)
        if not p or p <= 0:
            p = _fallback_kvmpris(fylke, bt)
        kvm_pris_per_type[bt] = p

    data = {
        "boligtype": np.random.choice(boligtyper, antall_boliger, p=boligtype_fordeling),
        "bra": np.random.normal(120, 40, antall_boliger).clip(30, 300),
        "byggeår": np.random.randint(1950, datetime.now().year, antall_boliger),
        "soverom": np.random.randint(2, 6, antall_boliger),
        "antall_bad": np.random.randint(1, 4, antall_boliger),
        "utleiedel": np.random.choice([0, 1], antall_boliger, p=[0.9, 0.1]),
        "parkering": np.random.choice([0, 1], antall_boliger, p=[0.7, 0.3]),
        "støyfaktor": np.random.uniform(0.5, 1.5, antall_boliger),
        "solforhold": np.random.uniform(0.5, 1.5, antall_boliger),
        "standard_faktor": np.random.uniform(0.8, 1.2, antall_boliger),
        "tomtestorrelse": np.random.normal(700, 200, antall_boliger).clip(100, 2500),
        "renoveringsaar": np.random.randint(1990, datetime.now().year, antall_boliger),
        "skolekrets_transport_faktor": np.random.uniform(0.9, 1.1, antall_boliger),
        "etasje": np.random.randint(1, 15, antall_boliger),
        "balkong": np.random.choice([0, 1], antall_boliger, p=[0.3, 0.7]),
        # TG og tomtekvalitet
        "tg": np.random.choice([0, 1, 2, 3], antall_boliger, p=[0.1, 0.2, 0.4, 0.3]),
        "tomt_kvalitet": np.random.choice(range(0, 6), antall_boliger, p=[0.05, 0.10, 0.25, 0.3, 0.2, 0.1]),
        "tomttype": np.random.choice(
            ["ingen_tomt", "hageflekk", "rekke_tomt", "normal_tomt", "stor_tomt", "premium_tomt"], antall_boliger,
            p=[0.08, 0.12, 0.25, 0.35, 0.15, 0.05]),
    }

    df = pd.DataFrame(data)

    typiske_kommuner = [
        "Oslo",
        "Bærum",
        "Asker",
        "Drammen",
        "Kristiansand",
        "Fredrikstad",
        "Sarpsborg",
        "Sandnes",
        "Tønsberg",
        "Moss",
        "Sandefjord",
        "Larvik",
        "Porsgrunn",
        "Skien",
        "Bodø",
        "Ålesund",
        "Molde",
        "Kristiansund",
        "Hamar",
        "Gjøvik",
        "Lillehammer",
        "Stavanger",
        "Bergen",
        "Trondheim",
        "Tromsø",
        "Lillestrøm",
        "Nordre Follo",
        "Haugesund",
        "Arendal",
        "Grimstad",
    ]
    vekt = np.ones(len(typiske_kommuner)) / len(typiske_kommuner)
    df["kommune"] = np.random.choice(typiske_kommuner, len(df), p=vekt)

    omr_keys = list(omradetype_faktor.keys())
    omr_p = [0.15, 0.2, 0.35, 0.2, 0.1]
    df["omradetype"] = np.random.choice(omr_keys, len(df), p=omr_p)

    df["fylke"] = fylke

    df["avstand_sentrum_km"] = df.apply(
        lambda row: beregn_avstand_km(row["kommune"], row["omradetype"])
                    + np.random.normal(0, 0.5),
        axis=1,
    )

    def _meta(ot, key, default):
        m = omradetype_meta.get(ot, {})
        return m.get(key, default)

    df["pop_tetthet"] = df["omradetype"].apply(
        lambda o: _meta(o, "tetthet", 1.0) + np.random.normal(0, 0.1)
    )
    df["skole_faktor"] = df["omradetype"].apply(
        lambda o: _meta(o, "skole", 1.0) + np.random.normal(0, 0.05)
    )

    df["prom_andel"] = np.where(
        df["byggeår"] < 1980,
        np.random.uniform(0.80, 0.90, len(df)),
        np.random.uniform(0.88, 0.95, len(df)),
    )
    df["prom"] = df["bra"] * df["prom_andel"]
    df["srom"] = df["bra"] - df["prom"]

    df["år_solgt"] = np.random.randint(2010, datetime.now().year, antall_boliger)

    df["etasje_faktor"] = np.where(
        df["boligtype"] == "leilighet",
        1 + (df["etasje"] * 0.01),
        1,
    )
    df["balkong_faktor"] = np.where(
        (df["boligtype"] == "leilighet") & (df["balkong"] == 1),
        1.05,
        1,
    )

    df["kommune_faktor"] = df["kommune"].str.lower().map(kommune_faktor).fillna(1.0)
    df["omradetype_faktor"] = df["omradetype"].map(omradetype_faktor)

    # Simuleringen har ikke ekte nabolag-data per bolig.
    # Derfor bruker vi en nøytral faktor i treningsdatasettet.
    df["nabolag_faktor"] = 1.0

    df["lokal_basispris"] = df["boligtype"].map(lambda bt: kvm_pris_per_type.get(bt, 45000))
    df["pris_per_kvm"] = (
        df["lokal_basispris"]
        * df["kommune_faktor"]
        * df["omradetype_faktor"]
        * df["nabolag_faktor"]
    )

    # TG og tomt-kvalitet direkte inn i pris
    df["tg_mult"] = df["tg"].apply(tg_multiplier)
    df["tomt_mult"] = df["tomt_kvalitet"].apply(tomt_kvalitet_multiplier)

    # Simuler realistiske tomttyper for treningsdata.
    df["tomttype_faktor"] = df["tomttype"].map(tomttype_faktor).fillna(1.0)

    df["salgspris"] = (
            df["bra"]
            * df["pris_per_kvm"]
            * df["tg_mult"]
            * df["tomt_mult"]
            * df["tomttype_faktor"]
            * df["etasje_faktor"]
            * df["balkong_faktor"]
    )

    # Klassifikasjon: lag fasit for under/riktig/overpriset
    kategori = np.random.choice(
        ["under", "riktig", "over"], size=len(df), p=[0.25, 0.50, 0.25]
    )
    justering = []
    for k in kategori:
        if k == "under":
            justering.append(np.random.uniform(0.75, 0.90))
        elif k == "riktig":
            justering.append(np.random.uniform(0.95, 1.05))
        else:
            justering.append(np.random.uniform(1.10, 1.30))
    df["prisantydning"] = df["salgspris"] * np.array(justering)

    return df


# ----------------- REGRESJONSMODELL ----------------- #

def tren_modell(data):
    kategori_variabler = ["boligtype", "fylke", "kommune", "omradetype", "tomttype"]
    ekskluder = ["salgspris", "år_solgt", "pris_kategori", "prisantydning"]

    X_cols = [c for c in data.columns if c not in ekskluder]
    X = data[X_cols]
    X = pd.get_dummies(X, columns=kategori_variabler, prefix=kategori_variabler)

    y = data["salgspris"]

    modell = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
        subsample=0.7,
    )
    modell.fit(X, y)
    return modell, X.columns


def lag_feature_forklaring(modell, funksjonsnavn):
    importance = modell.feature_importances_
    sort_idx = np.argsort(importance)[::-1]
    forklaring = []
    for idx in sort_idx:
        if importance[idx] <= 0:
            continue
        forklaring.append(
            {"feature": str(funksjonsnavn[idx]), "viktighet": float(importance[idx])}
        )
    return forklaring


# ----------------- ENKELT-OBJEKT VERDIVURDERING ----------------- #

def beregn_verdi_for_bolig(bolig_input, modell, funksjonsnavn, makrodata):
    df = pd.DataFrame([bolig_input]).copy()

    fylke = bolig_input.get("fylke", "Viken")
    kommune = bolig_input.get("kommune", fylke)
    omradetype = bolig_input.get("omradetype", "normal_bydel")
    nabolag = bolig_input.get("nabolag", "")

    meta = omradetype_meta.get(omradetype, omradetype_meta["normal_bydel"])
    df["avstand_sentrum_km"] = beregn_avstand_km(kommune, omradetype)
    df["pop_tetthet"] = meta["tetthet"]
    df["skole_faktor"] = meta["skole"]

    df["prom_andel"] = 0.90 if df["byggeår"].iloc[0] >= 1980 else 0.85
    df["prom"] = df["bra"] * df["prom_andel"]
    df["srom"] = df["bra"] - df["prom"]

    df["etasje_faktor"] = 1 + (df["etasje"] * 0.01) if df["boligtype"].iloc[0] == "leilighet" else 1
    df["balkong_faktor"] = 1.05 if (df["boligtype"].iloc[0] == "leilighet" and df["balkong"].iloc[0] == 1) else 1

    df["tg_mult"] = df["tg"].apply(tg_multiplier)
    df["tomt_mult"] = df["tomt_kvalitet"].apply(tomt_kvalitet_multiplier)
    if df["boligtype"].iloc[0] == "leilighet":
        df["tomt_kvalitet"] = 0.0
        df["tomt_mult"] = 1.0
    oppussing = bolig_input.get("oppussing_nivaa", "vedlikeholdt")
    opp_mult = oppussing_multiplier(oppussing)
    if bolig_input.get("er_nybygg", False):
        opp_mult = max(1.0, opp_mult)
    eldre_mult = eldre_bygg_multiplier(
        bolig_input.get("byggeår"),
        bolig_input.get("renoveringsaar"),
        oppussing,
    )

    tomttype = bolig_input.get("tomttype", "normal_tomt")
    df["tomttype"] = tomttype
    df["tomttype_faktor"] = tomttype_faktor.get(tomttype, 1.0)

    kvmpris_fylke = hent_kvmpris_selveier(fylke, df["boligtype"].iloc[0], bruk_kun_cache=False)
    if not kvmpris_fylke or kvmpris_fylke <= 0:
        kvmpris_fylke = _fallback_kvmpris(fylke, df["boligtype"].iloc[0])

    k_faktor = kommune_faktor.get(kommune.lower(), 1.0)
    o_faktor = omradetype_faktor.get(omradetype, 1.0)
    n_faktor = nabolag_faktor.get(str(nabolag).lower().strip(), 1.0)
    nabolag_key = str(nabolag).lower().strip()
    lokal_nabolag_kvmpris = nabolag_kvmpris.get(nabolag_key)

    df["fylke"] = fylke
    df["kommune"] = kommune
    df["omradetype"] = omradetype
    df["kommune_faktor"] = k_faktor
    df["omradetype_faktor"] = o_faktor
    df["nabolag_faktor"] = n_faktor

    df["lokal_basispris"] = lokal_nabolag_kvmpris if lokal_nabolag_kvmpris else kvmpris_fylke
    if lokal_nabolag_kvmpris and df["boligtype"].iloc[0] == "leilighet":
        df["pris_per_kvm"] = lokal_nabolag_kvmpris
        df["kommune_faktor"] = 1.0
        df["omradetype_faktor"] = 1.0
        df["nabolag_faktor"] = 1.0
    else:
        df["pris_per_kvm"] = kvmpris_fylke * k_faktor * o_faktor * n_faktor

    df_model = pd.get_dummies(
        df,
        columns=["boligtype", "fylke", "kommune", "omradetype", "tomttype"],
        prefix=["boligtype", "fylke", "kommune", "omradetype", "tomttype"],
    )

    for col in funksjonsnavn:
        if col not in df_model.columns:
            df_model[col] = 0
    df_model = df_model[funksjonsnavn]

    rå_verdi = modell.predict(df_model)[0]

    nybygg_mult = nybygg_multiplier(
        bolig_input.get("byggeår"),
        bolig_input.get("renoveringsaar"),
        bolig_input.get("bra"),
        bolig_input.get("er_nybygg", False),
    )
    tg_mult = tg_multiplier(bolig_input.get("tg", 2))
    tomt_mult = tomt_kvalitet_multiplier(bolig_input.get("tomt_kvalitet", 0))

    # Alder påvirker også effektiv kvm-pris litt.
    alder = max(0, datetime.now().year - int(bolig_input.get("byggeår", datetime.now().year)))

    if bolig_input.get("boligtype") == "leilighet":
        alder_kvm_mult = max(0.82, 1 - (alder * 0.0012))
    else:
        alder_kvm_mult = max(0.88, 1 - (alder * 0.0008))

    # Totalrenovert/nullstiller deler av alderseffekten.
    if oppussing == "totalrenovert":
        alder_kvm_mult = min(1.0, alder_kvm_mult + 0.10)
    elif oppussing == "oppgradert":
        alder_kvm_mult = min(1.0, alder_kvm_mult + 0.05)

    # Ikke dobbelstraff alder: eldre bygg-justering og alder/kvm beskriver mye av samme effekt.
    # Vi bruker derfor den strengeste av dem, ikke produktet av begge.
    alder_total_mult = min(eldre_mult, alder_kvm_mult)
    verdi = rå_verdi * nybygg_mult * opp_mult * alder_total_mult

    # Dagens markedsverdi skal ikke diskonteres med makro på nytt.
    # Makro brukes kun som scenarioanalyse.
    makro_mult_base = 1.0
    verdi_base = verdi
    verdi_lav_rente = verdi * makro_multiplier(makrodata, stress="lav_rente")
    verdi_høy_rente = verdi * makro_multiplier(makrodata, stress="høy_rente")

    år_til_fremsyn = 2035 - datetime.now().year
    vekst_år = 0.035
    kumulativ = (1 + vekst_år) ** år_til_fremsyn
    verdi_2035 = verdi_base * kumulativ

    return {
        "rå_verdi": rå_verdi,
        "verdi_justert": verdi_base,
        "verdi_lav_rente": verdi_lav_rente,
        "verdi_høy_rente": verdi_høy_rente,
        "verdi_2035": verdi_2035,
        "nybygg_multiplier": nybygg_mult,
        "eldre_bygg_multiplier": eldre_mult,
        "alder_kvm_multiplier": alder_kvm_mult,
        "alder_total_multiplier": alder_total_mult,
        "tg_mult": tg_mult,
        "tomt_mult": tomt_mult,
        "tomttype_faktor": tomttype_faktor.get(bolig_input.get("tomttype", "normal_tomt"), 1.0),
        "makro_mult_base": makro_mult_base,
    }


def skriv_rapport(bolig_input, resultat, makrodata, feature_rank):
    print("\n---------------- VERDIVURDERING ----------------")
    print(f"Fylke: {bolig_input.get('fylke')}")
    print(f"Kommune: {bolig_input.get('kommune')}")
    print(f"Områdetype: {bolig_input.get('omradetype')}")
    if bolig_input.get("nabolag"):
        print(f"Nabolag: {bolig_input.get('nabolag')}")
        lokal_kvm = nabolag_kvmpris.get(str(bolig_input.get("nabolag")).lower().strip())
        if lokal_kvm:
            print(f"Lokal nabolag-kvmpris brukt: {format_nok(lokal_kvm)} per kvm")

    print(f"Nåverdi (base): {format_nok(resultat['verdi_justert'])}")
    print(f"Nybygg-/standard-multiplier: {resultat.get('nybygg_multiplier', 1.0):.2f}x")
    if bolig_input.get("er_nybygg"):
        print("Nybyggvalg: ja – utvikler-/nybyggpremium er aktivert.")
    else:
        print("Nybyggvalg: nei – bruker bruktbolig/nesten-ny logikk.")
    if resultat.get("nybygg_multiplier", 1.0) >= 1.20:
        print("Nybyggsignal: Verdien inkluderer nybygg-/utviklerpremium.")

    if bolig_input.get("prisantydning"):
        pris = float(bolig_input.get("prisantydning"))
        modellverdi = float(resultat["verdi_justert"])
        avvik = pris - modellverdi
        avvik_pct = (avvik / modellverdi) * 100 if modellverdi else 0
        print(f"Prisantydning: {format_nok(pris)}")
        print(f"Avvik mot modell: {format_nok(avvik)} ({avvik_pct:.1f} %)")
        if avvik_pct <= -15:
            print("Markedssignal: Mulig nødsalg / underpriset objekt / særskilt negativ faktor.")
        elif avvik_pct >= 15:
            print("Markedssignal: Mulig overpriset objekt / selger tester markedet.")
        else:
            print("Markedssignal: Prisantydning ligger innenfor normal modellavstand.")

    print(f"Stress lav rente: {format_nok(resultat['verdi_lav_rente'])}")
    print(f"Stress høy rente: {format_nok(resultat['verdi_høy_rente'])}")
    print(f"Fremtidsscenario 2035: {format_nok(resultat['verdi_2035'])}")

    print("\nInfo om objektet:")
    print(f"  Boligtype: {bolig_input.get('boligtype')}")
    print(f"  BRA: {bolig_input.get('bra')} kvm")
    print(f"  Byggeår: {bolig_input.get('byggeår')}, Renovert: {bolig_input.get('renoveringsaar')}")
    print(f"  Nybygg/prosjektbolig: {'ja' if bolig_input.get('er_nybygg') else 'nei'}")
    if not bolig_input.get("er_nybygg") and resultat.get("nybygg_multiplier", 1.0) > 1.01:
        print("  Nesten-ny bruktbolig: ja")
    if resultat.get("eldre_bygg_multiplier", 1.0) < 1.0:
        print(f"  Eldre bygg-justering: {resultat.get('eldre_bygg_multiplier'):.2f}x")

    if resultat.get("alder_kvm_multiplier", 1.0) < 1.0:
        print(f"  Alder/kvm-justering: {resultat.get('alder_kvm_multiplier'):.2f}x")
    if resultat.get("alder_total_multiplier", 1.0) < 1.0:
        print(f"  Samlet alderjustering brukt: {resultat.get('alder_total_multiplier'):.2f}x")
    print(f"  Soverom: {bolig_input.get('soverom')}, Bad: {bolig_input.get('antall_bad')}")
    print(f"  Garasje/parkering: {bolig_input.get('parkering')}, Utleiedel: {bolig_input.get('utleiedel')}")
    print(f"  Tilstandsgrad (TG0–TG3, egendefinert): {bolig_input.get('tg')}")
    print(f"  Tomtekvalitet (0–5): {bolig_input.get('tomt_kvalitet')}")
    print(f"  Tomttype: {bolig_input.get('tomttype')}")
    if bolig_input.get("er_nybygg"):
        print("  Standard: nybyggstandard")
    else:
        print(f"  Oppussing: {bolig_input.get('oppussing_nivaa', 'vedlikeholdt')}")

    print("\nMakroforhold brukt i vurderingen:")
    print(f"  Styringsrente: {makrodata.get('styringsrente_prosent')} %")
    print(f"  KPI-ATE (år/år): {makrodata.get('kpi_ate_yoy_prosent')} %")
    print(f"  Arbeidsledighet AKU: {makrodata.get('aku_rate_prosent')} %")

    print("\nModellen mener disse driver mest verdi (feature-importance):")
    for item in feature_rank[:10]:
        print(f"  {item['feature']}: {round(item['viktighet'] * 100, 2)} %")
    print("------------------------------------------------\n")


# ----------------- KLASSIFIKASJON ----------------- #

def lag_prisklasser_for_data(data_med_priser):
    df = data_med_priser.copy()
    ratio = df["prisantydning"] / df["salgspris"]
    conditions = [
        ratio <= 0.93,
        (ratio > 0.93) & (ratio < 1.07),
        ratio >= 1.07,
    ]
    choices = ["underpriset", "riktig_priset", "overpriset"]
    df["pris_kategori"] = np.select(conditions, choices, default="riktig_priset")
    return df


def tren_prisklassemodell(data_med_klasser):
    kategori_variabler = ["boligtype", "fylke", "kommune", "omradetype", "tomttype"]
    # prisantydning brukes til å lage fasit-kategorien, så den må ekskluderes.
    # Ellers lærer modellen snarveien direkte fra prisantydning/salgspris-ratioen.
    ekskluder = ["salgspris", "år_solgt", "pris_kategori", "prisantydning"]

    feature_cols = [c for c in data_med_klasser.columns if c not in ekskluder]
    X = data_med_klasser[feature_cols]
    X = pd.get_dummies(X, columns=kategori_variabler, prefix=kategori_variabler)

    y = data_med_klasser["pris_kategori"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    cls_model = RandomForestClassifier(
        n_estimators=600,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    cls_model.fit(X_train, y_train)
    y_pred = cls_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n--- Klassifikasjonsmodell: prisnivå ---")
    print(f"Treffsikkerhet (accuracy) på testdata: {acc:.3f}")

    rapport = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    print("\nTreffsikkerhet per klasse (forenklet):")
    for kategori in ["underpriset", "riktig_priset", "overpriset"]:
        info = rapport.get(kategori, {})
        print(
            f"  {kategori:15s}: "
            f"precision={info.get('precision', 0):.2f}, "
            f"recall={info.get('recall', 0):.2f}"
        )

    return cls_model, X.columns


def kjør_prisklasse_demo(fylke):
    data = simulering(antall_boliger=60000, fylke=fylke)
    data_med_klasser = lag_prisklasser_for_data(data)

    print(f"\n=== KLASSIFIKASJONSANALYSE – PRISNIVÅ FOR BOLIGER I {fylke.upper()} ===")

    fordeling = data_med_klasser["pris_kategori"].value_counts(normalize=True).round(3) * 100
    print("\nFasit-fordeling i simulert marked:")
    for kategori, andel in fordeling.items():
        print(f"  {kategori:15s}: {andel:5.1f} %")

    cls_model, feature_names = tren_prisklassemodell(data_med_klasser)

    eksempel = data_med_klasser.sample(5, random_state=42)
    kategori_variabler = ["boligtype", "fylke", "kommune", "omradetype", "tomttype"]

    X_eksempel = eksempel[
        [
            c
            for c in data_med_klasser.columns
            if c not in ["salgspris", "år_solgt", "pris_kategori", "prisantydning"]
        ]
    ]
    X_eksempel = pd.get_dummies(
        X_eksempel, columns=kategori_variabler, prefix=kategori_variabler
    )
    for col in feature_names:
        if col not in X_eksempel.columns:
            X_eksempel[col] = 0
    X_eksempel = X_eksempel[feature_names]

    pred = cls_model.predict(X_eksempel)

    print("\nEksempler – modellens vurdering av prisnivå:")
    for i in range(len(eksempel)):
        rad = eksempel.iloc[i]
        fasit = rad["pris_kategori"]
        modell = pred[i]
        ratio = rad["prisantydning"] / rad["salgspris"]

        print(
            f"\nBolig {i + 1}: {rad['boligtype']} i {rad['kommune']} ({rad['omradetype']})"
        )
        print(
            f"  BRA: {rad['bra']:.0f} kvm, pris/m²: {int(rad['pris_per_kvm']):,} kr".replace(
                ",", " "
            )
        )
        print(f"  Salgspris (fasit): {format_nok(rad['salgspris'])}")
        print(
            f"  Prisantydning:      {format_nok(rad['prisantydning'])} "
            f"(ratio: {ratio:.2f}x)"
        )
        print(f"  Fasit-kategori:     {fasit}")
        print(f"  Modellens vurdering:{modell}")

        if modell == "underpriset":
            print("  → Modellen mener prisantydningen trolig er for lav i forhold til markedet.")
        elif modell == "overpriset":
            print("  → Modellen mener prisantydningen trolig er for høy.")
        else:
            print("  → Modellen mener prisantydningen er omtrent på nivå med markedet.")


# ----------------- CLUSTERING ----------------- #

def beskriv_cluster(rad, cluster_id):
    bra = rad["bra"]
    pris = rad["salgspris"]
    pris_kvm = rad["pris_per_kvm"]
    avstand = rad["avstand_sentrum_km"]

    if pris_kvm > 75000 and avstand < 3:
        txt = "dyre boliger tett på sentrum (typisk byleiligheter)"
    elif pris_kvm > 60000 and avstand < 7:
        txt = "relativt kostbare boliger i attraktive bydeler"
    elif bra > 140 and avstand > 10:
        txt = "store boliger langt fra sentrum"
    elif bra < 80 and pris_kvm < 50000:
        txt = "mindre, rimeligere boliger"
    else:
        txt = "middels store boliger i et normalt prisnivå"

    return (
        f"Cluster {cluster_id}: {txt}. "
        f"Snittstørrelse ~{bra:.0f} kvm, pris/m² ~{int(pris_kvm):,} kr, "
        f"avstand sentrum ~{avstand:.1f} km."
    ).replace(",", " ")


def kjør_clustering_demo(fylke, antall_boliger=3000, n_clusters=4):
    data = simulering(antall_boliger=antall_boliger, fylke=fylke)

    cluster_features = ["bra", "salgspris", "pris_per_kvm", "avstand_sentrum_km", "standard_faktor"]
    df_cluster = data[cluster_features].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_cluster)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    data["cluster"] = labels

    print(f"\n=== CLUSTERING – SEGMENTERING AV BOLIGMARKEDET I {fylke.upper()} ===")

    cluster_summary = data.groupby("cluster")[cluster_features].mean().round(1)
    print("\nGjennomsnittstall per cluster:")
    print(cluster_summary)

    print("\nTolkning av segmentene:")
    for cid, rad in cluster_summary.iterrows():
        print(" ", beskriv_cluster(rad, cid))

    try:
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        plt.figure()
        for c in range(n_clusters):
            idx = labels == c
            plt.scatter(
                X_pca[idx, 0],
                X_pca[idx, 1],
                label=f"Cluster {c}",
                s=20,
                alpha=0.7,
            )

        plt.xlabel("PCA komponent 1")
        plt.ylabel("PCA komponent 2")
        plt.title(f"PCA-visualisering av boligsegmenter – {fylke}")
        plt.legend()
        plt.tight_layout()
        plt.show()

        print("\nForklaring:")
        print("  • PCA reduserer 5 boligvariabler til 2 dimensjoner.")
        print("  • Punkter som ligger nær hverandre representerer like boliger.")
        print("  • Fargene viser hvilke segmenter K-means fant.")
        print("  • Dette gir et kart over hvordan boligmarkedet naturlig deler seg i grupper.")

    except Exception as e:
        logging.error(f"Klarte ikke å vise PCA-plot: {e}")


# ----------------- INTERAKTIV ANALYSE (VALG 1) ----------------- #

def kjør_analyse(fylke):
    makro = hent_makrodata()
    treningsdata = simulering(antall_boliger=60000, fylke=fylke)
    modell, funksjonsnavn = tren_modell(treningsdata)
    feature_rank = lag_feature_forklaring(modell, funksjonsnavn)

    print("\n--- Analyserer boligens verdi basert på dine kriterier ---")
    print(f"(Fylke: {fylke})")

    kommune = input("Hvilken kommune? (f.eks. Sarpsborg): ").strip()
    if not kommune:
        kommune = fylke

    print(
        "Områdetype eller nabolag "
        "(sentrum_kjerne, indre_by, normal_bydel, forstad, landlig, "
        "eller f.eks. Tune, Lande, Fagerborg, Frogner, Ensjø, Holmenkollen)"
    )
    omr_in = input("Skriv områdetyper/navn: ").strip().lower()
    nabolag = omr_in
    mapped = omradetype_alias.get(omr_in, omr_in)
    if mapped not in omradetype_faktor:
        print("Ukjent område/nabolag – bruker 'normal_bydel'.")
        omradetype = "normal_bydel"
    else:
        omradetype = mapped

    boligtype_in = input(
        "Boligtype (leilighet, rekkehus, tomannsbolig, enebolig, eller f.eks. enebolig i rekke): ").strip().lower()
    boligtype_alias = {
        "enebolig i rekke": "rekkehus", "kjedet enebolig": "rekkehus",
        "rekke": "rekkehus", "småhus": "rekkehus", "tomanns": "tomannsbolig",
        "tomanns bolig": "tomannsbolig", "enebolig": "enebolig",
        "rekkehus": "rekkehus", "tomannsbolig": "tomannsbolig", "leilighet": "leilighet",
    }
    boligtype = boligtype_alias.get(boligtype_in, boligtype_in)
    if boligtype not in boligtyper_modell:
        print("Ukjent boligtype – bruker 'rekkehus' som standard.")
        boligtype = "rekkehus"

    bra = float(input("BRA (kvm): "))
    byggeår = int(input("Byggeår (f.eks. 1985): "))
    er_nybygg = input("Er dette nybygg/prosjektbolig? (ja/nei): ").strip().lower() == "ja"
    soverom = int(input("Antall soverom: "))
    antall_bad = int(input("Antall bad: "))

    tomt_input = input(
        "Tomtestørrelse i kvm (skriv 0 hvis leilighet, eller skriv tomttype hvis du er usikker): ").strip().lower()
    tomttype_hint = ""
    if not tomt_input:
        tomtestorrelse = 0 if boligtype == "leilighet" else 300
    else:
        try:
            tomtestorrelse = float(tomt_input)
        except ValueError:
            tomttype_hint = tomt_input
            print("Tolker dette som tomttype. Bruker 300 kvm som standard tomtestørrelse.")
            tomtestorrelse = 300

    if boligtype == "leilighet" or tomtestorrelse <= 0:
        tomttype = "ingen_tomt"
        print("Leilighet/0 kvm tomt valgt – setter tomttype automatisk til 'ingen_tomt'.")
    else:
        print(
            "Tomttype (hageflekk, rekke_tomt, normal_tomt, stor_tomt, premium_tomt, eller f.eks. 'enebolig i rekke', 'kjedet enebolig', 'utsikt')")
        tomttype_in = input("Skriv tomttype: ").strip().lower()
        if not tomttype_in and tomttype_hint:
            tomttype_in = tomttype_hint

        if not tomttype_in:
            if tomtestorrelse <= 80:
                tomttype = "hageflekk"
            elif tomtestorrelse <= 350:
                tomttype = "rekke_tomt"
            elif tomtestorrelse <= 900:
                tomttype = "normal_tomt"
            elif tomtestorrelse <= 1600:
                tomttype = "stor_tomt"
            else:
                tomttype = "premium_tomt"
        else:
            tomttype = tomttype_alias.get(tomttype_in, tomttype_in)
            if tomttype not in tomttype_faktor:
                print("Ukjent tomttype – bruker automatisk vurdering fra tomtestørrelse.")
                tomttype = "normal_tomt"

    utleiedel = 1 if input("Utleiedel? (ja/nei): ").strip().lower() == "ja" else 0
    parkering = 1 if input("Egen garasje/parkeringsplass? (ja/nei): ").strip().lower() == "ja" else 0

    if er_nybygg:
        oppussing_nivaa = "totalrenovert"
        print("Nybygg valgt – setter standard automatisk til 'totalrenovert/nybyggstandard'.")
    else:
        print("Oppussing (ingen, vedlikeholdt, oppgradert, totalrenovert)")
        oppussing_nivaa = input("Skriv nivå: ").strip().lower() or "vedlikeholdt"
    tg = float(input("Tilstandsgrad TG (0–3, der 3 er topp stand, 0 er dårlig stand): ").strip() or "2")
    if boligtype == "leilighet":
        tomt_kvalitet = 0.0
        print("Leilighet valgt – hopper over tomtekvalitet og setter den til 0.")
    else:
        tomt_kvalitet = float(input("Tomtekvalitet (0–5, 0 = midt i feltet, 5 = premium utsiktstomt): ").strip() or "0")

    etasje = 0
    balkong = 0
    if boligtype == "leilighet":
        etasje_in = input("Hvilken etasje (0 hvis usikker): ")
        etasje = int(etasje_in) if etasje_in.isdigit() else 0
        balkong_in = input("Har boligen balkong? (ja/nei): ").strip().lower()
        balkong = 1 if balkong_in == "ja" else 0

    reno_in = input("År for siste større renovering (0 hvis ingen): ").strip()
    renoveringsaar = int(reno_in) if reno_in.isdigit() else 0
    prisantydning_in = input("Prisantydning i NOK (0 hvis ukjent): ").strip().replace(" ", "")
    prisantydning = float(prisantydning_in) if prisantydning_in.replace(".", "", 1).isdigit() and float(
        prisantydning_in) > 0 else None

    bolig_input = {
        "fylke": fylke, "kommune": kommune, "omradetype": omradetype, "nabolag": nabolag,
        "boligtype": boligtype, "bra": bra, "byggeår": byggeår, "er_nybygg": er_nybygg,
        "soverom": soverom, "antall_bad": antall_bad, "utleiedel": utleiedel,
        "parkering": parkering, "tomtestorrelse": tomtestorrelse, "tomttype": tomttype,
        "renoveringsaar": renoveringsaar, "støyfaktor": 1.0, "solforhold": 1.0,
        "standard_faktor": 1.0, "skolekrets_transport_faktor": 1.0,
        "etasje": etasje, "balkong": balkong, "tg": tg, "tomt_kvalitet": tomt_kvalitet,
        "oppussing_nivaa": oppussing_nivaa, "prisantydning": prisantydning,
    }

    resultat = beregn_verdi_for_bolig(bolig_input, modell, funksjonsnavn, makro)
    skriv_rapport(bolig_input=bolig_input, resultat=resultat, makrodata=makro, feature_rank=feature_rank)


# ----------------- MAIN-MENY ----------------- #

def main():
    print("Velg analyse:")
    print("1: Enkelt-objekt verdivurdering (regresjon + scenarier)")
    print("2: Klassifisering av under/over/riktig pris (klassifikasjon)")
    print("3: Segmentering av markedet (clustering)")

    valg = input("Skriv 1, 2 eller 3: ").strip()

    if valg in ("1", "2", "3"):
        fylke = input("Hvilket fylke gjelder analysen? (f.eks. Viken, Oslo, Vestland): ").strip()
        if not fylke:
            fylke = "Viken"
    else:
        fylke = "Viken"

    if valg == "1":
        kjør_analyse(fylke)
    elif valg == "2":
        kjør_prisklasse_demo(fylke)
    elif valg == "3":
        kjør_clustering_demo(fylke)
    else:
        print("Ugyldig valg, avslutter.")


if __name__ == "__main__":
    main()
