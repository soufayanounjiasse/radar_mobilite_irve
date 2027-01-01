"""Connecteurs résilients : Géoplateforme IGN, IRVE (ODRÉ) et Open-Meteo.

Test rapide, depuis la racine du projet :
    python src/api_clients.py
"""
import logging
from functools import lru_cache
from statistics import mean

import requests
from tenacity import (before_sleep_log, retry, retry_if_exception,
                      stop_after_attempt, wait_exponential)

URL_IGN = "https://data.geopf.fr/geocodage/search"
URL_IRVE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/bornes-irve"
URL_METEO = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT = (5, 30)  # secondes : (connexion, lecture)

log = logging.getLogger(__name__)
session = requests.Session()
session.headers["User-Agent"] = "radar-mobilite-irve/0.1 (projet universitaire)"


def _est_temporaire(erreur: BaseException) -> bool:
    """On réessaie sur coupure réseau, timeout, 429 et 5xx, pas sur les autres 4xx."""
    if isinstance(erreur, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(erreur, requests.HTTPError) and erreur.response is not None:
        code = erreur.response.status_code
        return code == 429 or code >= 500
    return False


@retry(retry=retry_if_exception(_est_temporaire),
       stop=stop_after_attempt(5),
       wait=wait_exponential(multiplier=1, min=2, max=30),
       before_sleep=before_sleep_log(log, logging.WARNING),
       reraise=True)
def _get_json(url: str, params: dict | None = None) -> dict:
    reponse = session.get(url, params=params, timeout=TIMEOUT)
    reponse.raise_for_status()
    return reponse.json()


# ---------- 1. Géocodage IGN ----------
def geocoder(adresse: str) -> dict | None:
    """Renvoie les coordonnées et codes d'une adresse, ou None si introuvable."""
    resultats = _get_json(URL_IGN, {"q": adresse, "limit": 1}).get("features", [])
    if not resultats:
        return None
    lon, lat = resultats[0]["geometry"]["coordinates"]
    props = resultats[0]["properties"]
    return {
        "latitude": lat,
        "longitude": lon,
        "code_postal": props.get("postcode"),
        "code_insee": props.get("citycode"),
        "score_geocodage": props.get("score"),
        "adresse_normalisee": props.get("label"),
    }


# ---------- 2. Bornes IRVE ----------
@lru_cache(maxsize=1)
def _champ_geo() -> str:
    """Lit dans les métadonnées du jeu de données le nom du champ géographique."""
    champs = _get_json(URL_IRVE).get("fields", [])
    for champ in champs:
        if champ.get("type") == "geo_point_2d":
            return champ["name"]
    raise RuntimeError(f"Aucun champ géographique : {[c['name'] for c in champs]}")


def bornes_autour(lat: float, lon: float, rayon_km: float = 2) -> list[dict]:
    """Enregistrements IRVE bruts dans le rayon donné (avec pagination)."""
    filtre = (f"within_distance({_champ_geo()}, "
              f"GEOM'POINT({lon} {lat})', {rayon_km}km)")
    bornes, decalage = [], 0
    while True:
        page = _get_json(f"{URL_IRVE}/records",
                         {"where": filtre, "limit": 100, "offset": decalage})
        bornes.extend(page["results"])
        decalage += 100
        # L'API refuse offset + limit > 10 000
        if decalage >= min(page["total_count"], 10_000):
            return bornes


# ---------- 3. Climat Open-Meteo ----------
def normales_saisonnieres(lat: float, lon: float,
                          debut: int = 2021, fin: int = 2025) -> dict:
    """Moyennes d'hiver (déc. à fév.) et d'été (juin à août) sur la période."""
    jours = _get_json(URL_METEO, {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{debut}-01-01",
        "end_date": f"{fin}-12-31",
        "daily": "temperature_2m_min,temperature_2m_mean",
        "timezone": "Europe/Paris",
    })["daily"]

    def moyenne(variable: str, mois: set[int]) -> float | None:
        valeurs = [v for date, v in zip(jours["time"], jours[variable])
                   if v is not None and int(date[5:7]) in mois]
        return round(mean(valeurs), 1) if valeurs else None

    hiver, ete = {12, 1, 2}, {6, 7, 8}
    return {
        "tmin_hiver": moyenne("temperature_2m_min", hiver),
        "tmoy_hiver": moyenne("temperature_2m_mean", hiver),
        "tmin_ete": moyenne("temperature_2m_min", ete),
        "tmoy_ete": moyenne("temperature_2m_mean", ete),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    site = geocoder("Place Louis-Armand, 75012 Paris")  # Gare de Lyon
    print("IGN :", site)
    if site:
        bornes = bornes_autour(site["latitude"], site["longitude"])
        print("IRVE :", len(bornes), "enregistrements")
        if bornes:
            print("Champs IRVE :", sorted(bornes[0]))
        print("Météo :", normales_saisonnieres(site["latitude"], site["longitude"]))
