"""What can be looked up: weather (Open-Meteo), headlines (Google News), web search (SearXNG).
Only the city or the search words are sent out, never the recording."""
import datetime
import ipaddress
import re
import socket
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit

import requests
import trafilatura

SEARXNG = "http://127.0.0.1:8889/search"
PAGES, PAGE_CHARS, PAGE_SECONDS = 2, 1500, 1.2  # how many result pages are read, how much of them, how long to wait
pool = ThreadPoolExecutor(8)
session = requests.Session()
session.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) voice-assistant"

SKY = {0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
       51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
       73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers", 82: "violent showers",
       85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm", 96: "thunderstorm with hail",
       99: "thunderstorm with hail"}
NEWS = r"\bnews\b|nouvelles|\binfos?\b|actu(alit[ée]s?)?\b"
WEEKDAYS = ["lundi|monday", "mardi|tuesday", "mercredi|wednesday", "jeudi|thursday", "vendredi|friday",
            "samedi|saturday|week-?end", "dimanche|sunday|week-?end"]
DAY = re.compile("demain|tomorrow|" + "|".join(WEEKDAYS), re.I)


def get(url, timeout=6, **params):
    r = session.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r


def days_asked(question, dates):
    """Which forecast days to give. A small model mixes them up when it gets the whole week."""
    q = question.lower()
    if re.search("après[- ]demain|day after tomorrow", q):
        return [2]
    if re.search("demain|tomorrow", q):
        return [1]
    if re.search(r"semaine|prochains jours|\bweek\b|next days", q):
        return range(7)
    return [i for i, d in enumerate(dates) if re.search(WEEKDAYS[d.weekday()], q)] or [0]


def weather(city, language, question):
    places = get("https://geocoding-api.open-meteo.com/v1/search", name=city.split(",")[0].strip(), count=1,
                 language=language).json().get("results")
    if not places:
        return f"No city named {city!r} was found. Ask the user to repeat the city."
    data = get("https://api.open-meteo.com/v1/forecast", latitude=places[0]["latitude"],
               longitude=places[0]["longitude"], timezone="auto", forecast_days=7,
               current="temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
               daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max").json()
    now, daily = data["current"], data["daily"]
    dates = [datetime.date.fromisoformat(d) for d in daily["time"]]
    out = [f"Weather in {places[0]['name']}, {places[0].get('country', '')}"]
    for i in days_asked(question, dates):
        if i == 0:
            out.append(f"Now: {SKY.get(now['weather_code'])}, {now['temperature_2m']:.0f}°C, feels like "
                       f"{now['apparent_temperature']:.0f}°C, wind {now['wind_speed_10m']:.0f} km/h")
        sky, chance = SKY.get(daily["weather_code"][i], ""), daily["precipitation_probability_max"][i] or 0
        odds = "no" if chance < 20 else "possible" if chance < 65 else "very likely"
        out.append(f"{['Today, ', 'Tomorrow, '][i] if i < 2 else ''}{dates[i]:%A %d %B}: {sky}, "
                   f"{odds} {'snow' if 'snow' in sky else 'rain'} ({chance}%), high "
                   f"{daily['temperature_2m_max'][i]:.0f}°C, low {daily['temperature_2m_min'][i]:.0f}°C")
    return "\n".join(out)


def news_titles(language, topic=""):
    country = {"fr": "FR", "en": "US"}[language]
    params = {"hl": language, "gl": country, "ceid": f"{country}:{language}"}
    if topic:
        params["q"] = topic + " when:7d"
    feed = get("https://news.google.com/rss" + ("/search" if topic else ""), **params)
    return [item.findtext("title") for item in ET.fromstring(feed.content).iter("item")]


def headlines(language, already_said):
    """Skips what was already told, so that "any other news?" gives others."""
    words = lambda text: set(re.findall(r"\w{5,}", text.lower()))
    titles = news_titles(language)
    fresh = [t for t in titles if len(words(t) & words(already_said)) < 3] or titles
    return "Main headlines right now:\n" + "\n".join(f"- {t}" for t in fresh[:8])


def is_public(url):
    """False for this machine and the local network: a search result must not make us read private pages."""
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    found = socket.getaddrinfo(u.hostname, u.port or 443, type=socket.SOCK_STREAM)
    return all(ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in found)


def read_page(url):
    """The main text of a page."""
    for _ in range(4):
        if not is_public(url):
            return ""
        with requests.get(url, headers=session.headers, timeout=2.5, stream=True, allow_redirects=False) as r:
            if r.is_redirect:
                url = urljoin(url, r.headers["location"])
                continue
            if not r.ok or "html" not in r.headers.get("content-type", ""):
                return ""
            html = r.raw.read(1_500_000, decode_content=True)
        return (trafilatura.extract(html, include_comments=False) or "")[:PAGE_CHARS]
    return ""


def search(words, language, again):
    """The summaries of the first results, with the text of the best pages.
    again: how many times this was already searched. Other pages are read then."""
    results = get(SEARXNG, 8, q=words, format="json", language=language).json()["results"]
    if not results:  # long queries sometimes find nothing
        short = " ".join(w for w in words.split() if len(w) > 3)
        results = get(SEARXNG, 8, q=short, format="json", language=language).json()["results"]
    first = PAGES * again if len(results) > PAGES * (again + 1) else 0
    results = (results[first:] + results[:first])[:6]
    pages, deadline = [pool.submit(read_page, r["url"]) for r in results[:PAGES]], time.time() + PAGE_SECONDS
    out = []
    for i, r in enumerate(results):
        text = f"[{urlsplit(r['url']).hostname}] {r.get('title', '')}: {r.get('content', '')}"
        try:
            text += "\n" + pages[i].result(max(0, deadline - time.time()))
        except Exception:
            pass  # no page, or too slow: the summary is enough
        out.append(text)
    return "\n\n".join(out) or "No results. Tell the user nothing was found."


def lookup(kind, words, language, question="", already_said="", again=0):
    """kind: WEATHER, NEWS or SEARCH. Returns text for the model, or None if the service is down."""
    for attempt in range(4):  # the free services are sometimes overloaded for a moment
        try:
            if kind == "WEATHER":
                return weather(words, language, question)
            if kind == "NEWS":
                return headlines(language, already_said)
            found = search(words, language, again)
            if re.search(NEWS, question, re.I):
                topic = re.sub(NEWS, "", words, flags=re.I).strip()
                found = "Latest news titles:\n" + "\n".join(news_titles(language, topic)[:5]) + "\n\n" + found
            return found
        except Exception as e:
            print(f"lookup failed: {kind} {type(e).__name__}", flush=True)
            time.sleep(0.3)
    return None
