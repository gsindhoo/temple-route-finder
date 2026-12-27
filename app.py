"""
Hindu Temple Route Finder
Run: streamlit run templetrail_app.py

Required:
  pip install streamlit streamlit-folium folium openrouteservice requests \
      geopy shapely pyproj streamlit-searchbox timezonefinder

.streamlit/secrets.toml:
  ORS_API_KEY = "your-openrouteservice-key"
  GOOGLE_MAPS_API_KEY = "your-google-places-api-key"

City fields are searchable dropdowns powered by ORS city suggestions.
Temple schedules are matched to nearby Google Places records and compared with
estimated arrival when Google publishes opening periods. Maps use OpenStreetMap
tiles and do not require a Google Maps browser key.
"""

from __future__ import annotations

import html
import logging
import math
import os
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Any

import folium
import openrouteservice
import requests
import streamlit as st
from geopy.distance import geodesic
from shapely.geometry import LineString, Point
from shapely.ops import transform
import pyproj
from streamlit_folium import st_folium
from streamlit_searchbox import st_searchbox

try:
    from timezonefinder import TimezoneFinder
    TZ_FINDER = TimezoneFinder()
except Exception:
    TZ_FINDER = None


# ---------------------------------------------------------------------------
# Page setup and visual styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TempleTrail | Hindu Temple Route Finder",
    page_icon="🛕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: linear-gradient(180deg,#fffaf3 0%,#f7f8fc 42%,#f7f8fc 100%); }
      .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
      h1,h2,h3 { color:#17243b; }
      h1 { font-family:'Playfair Display',serif !important; letter-spacing:-.5px; }
      [data-testid="stMetric"] { background:#fff; border:1px solid #e8eaf0;
        padding:16px 18px; border-radius:16px; box-shadow:0 5px 18px #1c2b4610; }
      [data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }
      div.stButton > button[kind="primary"] { background:#b45309; border:0;
        border-radius:12px; font-weight:700; min-height:46px; }
      div.stButton > button { border-radius:11px; }
      .hero { padding:26px 30px; border-radius:22px; color:white;
        background:linear-gradient(115deg,#713f12 0%,#b45309 55%,#e29a36 100%);
        box-shadow:0 12px 30px #713f1228; margin-bottom:22px; }
      .hero h1 { color:white !important; margin:0 0 6px 0; font-size:2.35rem; }
      .hero p { color:#fff4e6; margin:0; font-size:1.02rem; }
      .muted { color:#64748b; font-size:.9rem; }
      .status-open { color:#166534; background:#dcfce7; padding:4px 9px; border-radius:20px; font-weight:700; }
      .status-closed { color:#991b1b; background:#fee2e2; padding:4px 9px; border-radius:20px; font-weight:700; }
      .status-unknown { color:#92400e; background:#fef3c7; padding:4px 9px; border-radius:20px; font-weight:700; }
      .weather-card { background:white; border:1px solid #e8eaf0; border-radius:14px;
        padding:12px 14px; min-height:112px; }
      [data-testid="stSelectbox"] [role="combobox"] { border-radius:12px; }
      div[data-testid="stTabs"] button { font-weight:700; }
      .section-kicker { color:#a45312; font-size:.76rem; font-weight:800;
        text-transform:uppercase; letter-spacing:.12em; }
      a { color:#a64b08 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🛕 TempleTrail</h1>
      <p>Discover Hindu temples along your journey. Plan thoughtful stops with route,
      weather and temple-hour information in one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

LOGGER = logging.getLogger("templetrail")
REQUEST_TIMEOUT = (8, 25)
USER_AGENT = "TempleTrail/2.0 (route planning app)"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = os.getenv(name, default)
    return str(value or "").strip()


ORS_KEY = secret("ORS_API_KEY")
GOOGLE_KEY = secret("GOOGLE_MAPS_API_KEY")

if not ORS_KEY:
    st.error(
        "OpenRouteService key is missing. Add ORS_API_KEY to "
        "`.streamlit/secrets.toml` or the Streamlit Cloud Secrets page, then restart/redeploy."
    )
    st.stop()

try:
    ors_client = openrouteservice.Client(key=ORS_KEY, timeout=25)
except Exception as exc:
    LOGGER.exception("Could not initialize OpenRouteService")
    st.error(f"Could not initialize the routing service: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# API helpers (cached, validated, with graceful failure)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def city_suggestions(query: str) -> list[str]:
    """Return prefix-matching city/locality labels for the searchable dropdown."""
    query = (query or "").strip()
    if len(query) < 2:
        return []
    try:
        response = ors_client.pelias_search(
            text=query, size=20,
            layers=["locality", "localadmin", "borough", "county", "region"],
        )
        results, seen = [], set()
        for feature in response.get("features", []):
            props = feature.get("properties", {})
            name = str(props.get("name") or "").strip()
            label = str(props.get("label") or name).strip()
            if name.casefold().startswith(query.casefold()) or label.casefold().startswith(query.casefold()):
                if label and label.casefold() not in seen:
                    seen.add(label.casefold())
                    results.append(label)
        return results[:12]
    except Exception:
        LOGGER.exception("City autocomplete failed")
        return []


def city_searchbox(searchterm: str) -> list[str]:
    return city_suggestions(searchterm)


@st.cache_data(ttl=3600, show_spinner=False)
def geocode_location(place_name: str) -> tuple[float, float, str] | None:
    place_name = (place_name or "").strip()
    if not place_name:
        return None
    try:
        response = ors_client.pelias_search(text=place_name, size=1)
        features = response.get("features", [])
        if not features:
            return None
        feature = features[0]
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) != 2:
            return None
        label = feature.get("properties", {}).get("label", place_name)
        return float(coords[1]), float(coords[0]), str(label)
    except Exception:
        LOGGER.exception("Geocoding failed for %s", place_name)
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def get_route_geometry(
    start_lat: float, start_lon: float, end_lat: float, end_lon: float
) -> tuple[list[tuple[float, float]], float, float]:
    """Return route points (lat,lon), distance miles and duration minutes."""
    route = ors_client.directions(
        coordinates=[[start_lon, start_lat], [end_lon, end_lat]],
        profile="driving-car",
        format="geojson",
    )
    features = route.get("features") or []
    if not features:
        raise ValueError("The routing service returned no route.")
    geometry = features[0].get("geometry", {}).get("coordinates", [])
    summary = features[0].get("properties", {}).get("summary", {})
    if len(geometry) < 2:
        raise ValueError("The route geometry is incomplete.")
    distance_miles = float(summary["distance"]) / 1609.344
    duration_mins = float(summary["duration"]) / 60
    points = [(float(p[1]), float(p[0])) for p in geometry if len(p) >= 2]
    if len(points) < 2:
        raise ValueError("The route geometry contains too few valid points.")
    return points, distance_miles, duration_mins


def create_route_corridor(
    route_points: list[tuple[float, float]], buffer_miles: float
):
    """Build a route corridor in a metric projection."""
    if len(route_points) < 2:
        raise ValueError("At least two route points are required.")
    stride = max(1, len(route_points) // 300)
    sampled = route_points[::stride]
    if sampled[-1] != route_points[-1]:
        sampled.append(route_points[-1])
    line = LineString([(lon, lat) for lat, lon in sampled])
    avg_lat = sum(lat for lat, _ in sampled) / len(sampled)
    # Local azimuthal-equidistant projection is more suitable than Web Mercator
    # for measuring a buffer in miles.
    local_crs = pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={avg_lat} +lon_0={sampled[0][1]} "
        "+datum=WGS84 +units=m +no_defs"
    )
    wgs84 = pyproj.CRS("EPSG:4326")
    to_metric = pyproj.Transformer.from_crs(
        wgs84, local_crs, always_xy=True
    ).transform
    to_wgs84 = pyproj.Transformer.from_crs(
        local_crs, wgs84, always_xy=True
    ).transform
    corridor = transform(to_wgs84, transform(to_metric, line).buffer(buffer_miles * 1609.344))
    return corridor, sampled


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_temples_along_route(
    sampled_points: tuple[tuple[float, float], ...], buffer_miles: float
) -> list[dict[str, Any]]:
    """Query multiple Overpass instances; fail only after all endpoints fail."""
    hosts = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass",
    ]
    stride = max(1, len(sampled_points) // 35)
    waypoints = list(sampled_points[::stride])
    if waypoints[-1] != sampled_points[-1]:
        waypoints.append(sampled_points[-1])
    radius = int(buffer_miles * 1609.344 * 1.15)
    coord_text = ",".join(f"{lat:.5f},{lon:.5f}" for lat, lon in waypoints)
    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="place_of_worship"]["religion"="hindu"](around:{radius},{coord_text});
      way["amenity"="place_of_worship"]["religion"="hindu"](around:{radius},{coord_text});
      relation["amenity"="place_of_worship"]["religion"="hindu"](around:{radius},{coord_text});
    );
    out center tags;
    """
    errors = []
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    for endpoint in hosts:
        try:
            response = requests.post(
                endpoint, data={"data": query}, headers=headers, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            payload = response.json()
            return payload.get("elements", [])
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{endpoint}: {exc}")
            LOGGER.warning("Overpass endpoint failed: %s", endpoint, exc_info=True)
    raise RuntimeError(
        "Temple map data is temporarily unavailable from all map-data providers. "
        "Please retry in a few minutes."
    )


@st.cache_data(ttl=900, show_spinner=False)
def get_weather(latitude: float, longitude: float, arrival_iso: str) -> dict[str, Any] | None:
    """Fetch forecast near the estimated arrival time from Open-Meteo."""
    try:
        arrival = datetime.fromisoformat(arrival_iso)
        start_date = arrival.date().isoformat()
        end_date = (arrival.date() + timedelta(days=1)).isoformat()
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "hourly": "temperature_2m,precipitation_probability,weather_code,wind_speed_10m",
                "timezone": "auto",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "start_date": start_date,
                "end_date": end_date,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            return None
        target = arrival.replace(minute=0, second=0, microsecond=0)
        target_text = target.strftime("%Y-%m-%dT%H:00")
        index = min(range(len(times)), key=lambda i: abs(
            (datetime.fromisoformat(times[i]) - target.replace(tzinfo=None)).total_seconds()
        ))
        code = hourly.get("weather_code", [None] * len(times))[index]
        return {
            "time": times[index],
            "temperature": safe_index(hourly.get("temperature_2m"), index),
            "precipitation": safe_index(hourly.get("precipitation_probability"), index),
            "wind": safe_index(hourly.get("wind_speed_10m"), index),
            "condition": weather_description(code),
        }
    except (requests.RequestException, ValueError, TypeError, IndexError):
        LOGGER.exception("Weather lookup failed at %.4f, %.4f", latitude, longitude)
        return None


def safe_index(values: Any, index: int):
    return values[index] if isinstance(values, list) and index < len(values) else None


def weather_description(code: Any) -> str:
    descriptions = {
        0: "Clear", 1: "Mostly clear", 2: "Partly cloudy", 3: "Cloudy",
        45: "Fog", 48: "Freezing fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
        71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers",
        81: "Showers", 82: "Heavy showers", 95: "Thunderstorm",
        96: "Thunderstorm with hail", 99: "Severe thunderstorm",
    }
    try:
        return descriptions.get(int(code), "Conditions unavailable")
    except (TypeError, ValueError):
        return "Conditions unavailable"


@st.cache_data(ttl=21600, show_spinner=False)
def google_temple_details(name: str, latitude: float, longitude: float) -> dict[str, Any]:
    """Find the closest matching Google Place and retrieve its published schedule."""
    maps_url = google_maps_url(name, latitude, longitude)
    empty = {
        "hours_text": None, "open_now": None, "hours_status": "No published hours",
        "hours_source": maps_url, "weekday_text": [], "periods": [],
        "place_name": None, "place_id": None,
    }
    if not GOOGLE_KEY:
        empty["hours_status"] = "Google Places API key not configured"
        return empty
    headers = {
        "Content-Type": "application/json", "X-Goog-Api-Key": GOOGLE_KEY,
        "X-Goog-FieldMask": (
            "places.id,places.displayName,places.location,places.regularOpeningHours,"
            "places.currentOpeningHours"
        ),
    }
    try:
        response = requests.post(
            "https://places.googleapis.com/v1/places:searchText", headers=headers,
            json={
                "textQuery": f"{name} Hindu temple",
                "locationBias": {"circle": {"center": {"latitude": latitude, "longitude": longitude}, "radius": 2500.0}},
                "maxResultCount": 8,
            }, timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        candidates = response.json().get("places", [])
        if not candidates:
            empty["hours_status"] = "No Google Maps place matched"
            return empty

        def score(place):
            loc = place.get("location") or {}
            plat, plon = loc.get("latitude"), loc.get("longitude")
            if plat is None or plon is None:
                return (10**9, 1)
            distance = geodesic((latitude, longitude), (plat, plon)).meters
            pname = (place.get("displayName") or {}).get("text", "")
            penalty = 0 if name.casefold() in pname.casefold() or pname.casefold() in name.casefold() else 1
            return distance, penalty

        place = min(candidates, key=score)
        if score(place)[0] > 5000:
            empty["hours_status"] = "No nearby matching Google Maps listing"
            return empty
        place_id = place.get("id")
        if place_id:
            detail = requests.get(
                f"https://places.googleapis.com/v1/places/{urllib.parse.quote(place_id, safe='')}",
                headers={"X-Goog-Api-Key": GOOGLE_KEY,
                         "X-Goog-FieldMask": "id,displayName,location,regularOpeningHours,currentOpeningHours"},
                timeout=REQUEST_TIMEOUT,
            )
            detail.raise_for_status()
            place = detail.json()
        regular = place.get("regularOpeningHours") or {}
        current = place.get("currentOpeningHours") or {}
        weekday_text = regular.get("weekdayDescriptions") or current.get("weekdayDescriptions") or []
        periods = regular.get("periods") or current.get("periods") or []
        return {
            "hours_text": " · ".join(weekday_text) if weekday_text else None,
            "open_now": current.get("openNow"),
            "hours_status": "Google Places schedule retrieved" if weekday_text or periods else "Google listing has no published hours",
            "hours_source": maps_url, "weekday_text": weekday_text, "periods": periods,
            "place_name": (place.get("displayName") or {}).get("text"), "place_id": place_id,
        }
    except requests.HTTPError as exc:
        LOGGER.warning("Google Places HTTP error for %s: %s", name, exc)
        empty["hours_status"] = "Google Places request rejected — check Places API access and billing"
        return empty
    except (requests.RequestException, ValueError, KeyError, TypeError):
        LOGGER.exception("Google Places hours lookup failed for %s", name)
        empty["hours_status"] = "Google Places lookup temporarily failed"
        return empty


def compare_arrival_to_hours(periods: list[dict[str, Any]], lat: float, lon: float,
                             arrival: datetime, origin_lat: float, origin_lon: float) -> tuple[str, str]:
    """Compare ETA to Google's weekly opening periods in the temple's local timezone."""
    if not periods or TZ_FINDER is None:
        return ("Schedule available — confirm arrival time" if periods else "Hours not published", "status-unknown")
    try:
        zone = TZ_FINDER.timezone_at(lat=lat, lng=lon)
        if not zone:
            return "Schedule available — confirm arrival time", "status-unknown"
        origin_zone = TZ_FINDER.timezone_at(lat=origin_lat, lng=origin_lon)
        if origin_zone:
            origin_aware = arrival.replace(tzinfo=ZoneInfo(origin_zone))
            local = origin_aware.astimezone(ZoneInfo(zone))
        else:
            local = arrival.replace(tzinfo=ZoneInfo(zone))
        day = (local.weekday() + 1) % 7  # Google: Sunday=0
        minute = local.hour * 60 + local.minute
        for period in periods:
            op, cl = period.get("open") or {}, period.get("close") or {}
            if "day" not in op or "time" not in op:
                continue
            od, ot = int(op["day"]), str(op["time"]).zfill(4)
            cd, ct = int(cl.get("day", od)), str(cl.get("time", "2359")).zfill(4)
            if od == cd == day:
                lo, hi = int(ot[:2])*60 + int(ot[2:]), int(ct[:2])*60 + int(ct[2:])
                if lo <= minute < hi:
                    return "Expected open at ETA", "status-open"
            elif day == od and minute >= int(ot[:2])*60 + int(ot[2:]):
                return "Expected open at ETA", "status-open"
            elif day == cd and minute < int(ct[:2])*60 + int(ct[2:]):
                return "Expected open at ETA", "status-open"
        return "Expected closed at ETA", "status-closed"
    except Exception:
        LOGGER.exception("ETA/opening-hours comparison failed")
        return "Schedule available — confirm arrival time", "status-unknown"


def google_maps_url(name: str, lat: float, lon: float) -> str:
    query = urllib.parse.quote_plus(f"{name} {lat:.6f},{lon:.6f}")
    return f"https://www.google.com/maps/search/?api=1&query={query}"


def calculate_off_route_distance(
    temple_lat: float, temple_lon: float, route_points: list[tuple[float, float]]
) -> tuple[float, int]:
    best_distance = float("inf")
    best_index = 0
    for index, (route_lat, route_lon) in enumerate(route_points):
        if abs(route_lat - temple_lat) <= 1.5 and abs(route_lon - temple_lon) <= 1.5:
            distance = geodesic((temple_lat, temple_lon), (route_lat, route_lon)).miles
            if distance < best_distance:
                best_distance, best_index = distance, index
    progress = int(round(best_index / max(1, len(route_points) - 1) * 100))
    return round(best_distance, 1), progress


def format_address(tags: dict[str, Any]) -> str:
    parts = [
        tags.get("addr:housenumber"), tags.get("addr:street"),
        tags.get("addr:city"), tags.get("addr:state"), tags.get("addr:postcode"),
    ]
    address = ", ".join(str(part) for part in parts if part)
    return address or "Address not listed in OpenStreetMap"


def route_weather_checkpoints(
    route_points: list[tuple[float, float]],
    total_miles: float,
    duration_minutes: float,
    departure: datetime,
) -> list[dict[str, Any]]:
    """Interpolate 0%,10%,...100% checkpoints along route distance."""
    line = LineString([(lon, lat) for lat, lon in route_points])
    points = []
    for percent in range(0, 101, 10):
        point = line.interpolate(percent / 100, normalized=True)
        elapsed = duration_minutes * percent / 100
        arrival = departure + timedelta(minutes=elapsed)
        forecast = get_weather(
            float(point.y), float(point.x), arrival.replace(tzinfo=None).isoformat()
        )
        points.append({
            "percent": percent,
            "lat": float(point.y),
            "lon": float(point.x),
            "miles": total_miles * percent / 100,
            "arrival": arrival,
            "weather": forecast,
        })
    return points



# ---------------------------------------------------------------------------
# Session state and city autocomplete
# ---------------------------------------------------------------------------
for key, default in {
    "origin_choice": None,
    "destination_choice": None,
    "search_results": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Preserve the user's chosen departure date/time across Streamlit reruns.
if "departure_date" not in st.session_state:
    st.session_state["departure_date"] = datetime.now().date()
if "departure_time" not in st.session_state:
    st.session_state["departure_time"] = (datetime.now() + timedelta(minutes=30)).time().replace(second=0, microsecond=0)


def render_city_input(label: str, key: str, placeholder: str):
    """Single searchable dropdown; typing queries city names beginning with input."""
    selected = st_searchbox(
        city_searchbox, key=f"{key}_searchbox", placeholder=placeholder,
        label=label, default=None, clear_on_submit=False, debounce=350,
    )
    return str(selected).strip() if selected else ""


# ---------------------------------------------------------------------------
# Search form
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("### Plan your journey")
    from_col, to_col, detour_col = st.columns([1.15, 1.15, 0.7])
    with from_col:
        origin_input = render_city_input("From", "origin", "Type a city name…")
    with to_col:
        destination_input = render_city_input("To", "destination", "Type a destination city…")
    with detour_col:
        mile_range = st.selectbox("Maximum temple detour", [5, 10, 15, 20, 25, 35, 40, 50], index=1)
    departure_col, _ = st.columns([1, 2])
    with departure_col:
        departure_date = st.date_input("Departure date", key="departure_date")
        departure_time = st.time_input("Departure time", key="departure_time")
    search_clicked = st.button("🔎 Find temples along my route", type="primary", use_container_width=True)

if search_clicked:
    if not origin_input or not destination_input:
        st.warning("Enter both a starting city and a destination.")
    elif origin_input.casefold() == destination_input.casefold():
        st.warning("Choose two different locations for your route.")
    else:
        with st.spinner("Finding your route, nearby temples and travel conditions…"):
            try:
                start_geo = geocode_location(origin_input)
                end_geo = geocode_location(destination_input)
                if not start_geo:
                    st.error(f"Couldn't identify the starting location: {origin_input}")
                elif not end_geo:
                    st.error(f"Couldn't identify the destination: {destination_input}")
                else:
                    route_points, total_miles, total_minutes = get_route_geometry(
                        start_geo[0], start_geo[1], end_geo[0], end_geo[1]
                    )
                    corridor, sampled = create_route_corridor(route_points, float(mile_range))
                    raw = fetch_temples_along_route(tuple(sampled), float(mile_range))
                    temples = []
                    seen = set()
                    for element in raw:
                        tags = element.get("tags") or {}
                        name = tags.get("name") or tags.get("name:en")
                        if not name:
                            continue
                        center = element.get("center") or {}
                        lat = element.get("lat", center.get("lat"))
                        lon = element.get("lon", center.get("lon"))
                        if lat is None or lon is None:
                            continue
                        lat, lon = float(lat), float(lon)
                        if not corridor.covers(Point(lon, lat)):
                            continue
                        off_route, progress = calculate_off_route_distance(lat, lon, sampled)
                        if off_route > mile_range:
                            continue
                        dedup_key = (name.casefold(), round(lat, 3), round(lon, 3))
                        if dedup_key in seen:
                            continue
                        seen.add(dedup_key)
                        google = google_temple_details(name, lat, lon)
                        temples.append({
                            "name": name, "lat": lat, "lon": lon,
                            "off_route_miles": off_route,
                            "est_extra_mins": int(round(off_route * 2 * 1.5)),
                            "progress_pct": progress,
                            "osm_hours": tags.get("opening_hours"),
                            "phone": tags.get("phone") or tags.get("contact:phone"),
                            "website": tags.get("website") or tags.get("contact:website"),
                            "deity": tags.get("deity"),
                            "address": format_address(tags),
                            "gmaps_url": google["hours_source"],
                            "google_hours": google["hours_text"],
                            "google_open_now": google["open_now"],
                            "google_periods": google["periods"],
                            "google_place_name": google["place_name"],
                            "hours_status": google["hours_status"],
                        })
                    temples.sort(key=lambda item: item["progress_pct"])
                    departure = datetime.combine(departure_date, departure_time)
                    checkpoints = route_weather_checkpoints(
                        route_points, total_miles, total_minutes, departure
                    )
                    for temple in temples:
                        temple_eta = departure + timedelta(
                            minutes=total_minutes * temple["progress_pct"] / 100 + temple["est_extra_mins"]
                        )
                        temple["eta"] = temple_eta
                        temple["arrival_status"], temple["arrival_class"] = compare_arrival_to_hours(
                            temple["google_periods"], temple["lat"], temple["lon"], temple_eta,
                            start_geo[0], start_geo[1]
                        )
                    st.session_state.search_results = {
                        "start_geo": start_geo, "end_geo": end_geo,
                        "route_points": route_points, "total_miles": total_miles,
                        "total_minutes": total_minutes, "mile_range": mile_range,
                        "temples": temples, "weather": checkpoints,
                        "departure": departure,
                    }
            except openrouteservice.exceptions.ApiError as exc:
                LOGGER.exception("OpenRouteService API error")
                st.error(f"The route service rejected the request: {exc}")
            except requests.RequestException:
                LOGGER.exception("Network error during route search")
                st.error("A network service is temporarily unavailable. Check your connection and retry.")
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                LOGGER.exception("Route search failed")
                st.error(f"Couldn't complete the search: {exc}")
            except Exception:
                LOGGER.exception("Unexpected route search error")
                st.error("Something unexpected happened. Please retry; the error has been logged.")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
results = st.session_state.search_results
if results:
    temples = results["temples"]
    st.markdown("## Your journey")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Driving distance", f"{results['total_miles']:.1f} mi")
    metric2.metric("Estimated drive", f"{results['total_minutes'] / 60:.1f} hrs")
    metric3.metric("Temples found", len(temples))
    st.caption(
        f"{results['start_geo'][2]} → {results['end_geo'][2]} · "
        f"Departure {results['departure'].strftime('%b %d, %Y at %I:%M %p')}"
    )

    temple_tab, weather_tab, map_tab = st.tabs(
        ["🛕 Temples along the way", "🌦️ Route weather", "🗺️ Interactive map"]
    )

    with temple_tab:
        if not temples:
            st.info(
                "No mapped Hindu temples were found within the selected detour range. "
                "Try a wider range. Results depend on OpenStreetMap coverage."
            )
        else:
            for number, temple in enumerate(temples, start=1):
                status_text = temple["arrival_status"]
                status_class = temple["arrival_class"]
                with st.container(border=True):
                    name_col, status_col = st.columns([3, 1.35])
                    with name_col:
                        st.markdown(f"### {number}. {temple['name']}")
                        st.caption(
                            f"📍 {temple['address']} · {temple['progress_pct']}% along the route"
                        )
                    with status_col:
                        st.markdown(
                            f'<div style="padding-top:14px"><span class="{status_class}">'
                            f'{html.escape(status_text)}</span></div>',
                            unsafe_allow_html=True,
                        )
                    a, b, c = st.columns(3)
                    a.metric("Off route", f"{temple['off_route_miles']:.1f} mi")
                    b.metric("Estimated detour", f"+{temple['est_extra_mins']} min")
                    c.metric("Route progress", f"{temple['progress_pct']}%")
                    st.markdown(
                        f"**Estimated arrival:** {temple['eta'].strftime('%a %b %d, %I:%M %p')} "
                        f"· **Hours:** {temple['hours_status']}"
                    )
                    if temple["google_hours"]:
                        st.caption(f"Google Maps weekly schedule: {temple['google_hours']}")
                    elif temple["osm_hours"]:
                        st.caption(f"Community-listed hours (OpenStreetMap): {temple['osm_hours']}")
                    else:
                        st.caption("No published weekly schedule found. Check the Google Maps listing for updates.")
                    details = []
                    if temple["deity"]:
                        details.append(f"Deity: {temple['deity'].title()}")
                    if temple["phone"]:
                        details.append(f"Phone: {temple['phone']}")
                    if details:
                        st.write(" · ".join(details))
                    link_cols = st.columns(2)
                    with link_cols[0]:
                        st.link_button("Open Google Maps", temple["gmaps_url"], use_container_width=True)
                    with link_cols[1]:
                        if temple["website"] and str(temple["website"]).startswith(("https://", "http://")):
                            st.link_button("Temple website", temple["website"], use_container_width=True)

    with weather_tab:
        st.markdown("### Weather along your route")
        st.caption("Explore the interactive route map. Select a checkpoint marker for its forecast and estimated arrival time.")
        weather_route = results["route_points"]
        midpoint_weather = weather_route[len(weather_route) // 2]
        weather_map = folium.Map(location=midpoint_weather, zoom_start=7,
                                 control_scale=True, tiles="OpenStreetMap", prefer_canvas=True)
        # Highlight the full journey with a white casing and a strong route line.
        folium.PolyLine(weather_route, color="#ffffff", weight=12, opacity=0.95,
                        tooltip="Driving route").add_to(weather_map)
        folium.PolyLine(weather_route, color="#c2410c", weight=7, opacity=1.0,
                        tooltip="Driving route").add_to(weather_map)
        for point in results["weather"]:
            wx = point["weather"] or {}
            temp, rain, wind = wx.get("temperature"), wx.get("precipitation"), wx.get("wind")
            temp_label = f"{round(float(temp))}°F" if temp is not None else "—°"
            condition = wx.get("condition") or "Forecast unavailable"
            popup_html = (f"<div style='font:14px Arial;min-width:190px'>"
                          f"<b>{html.escape(str(condition))}</b><br>"
                          f"<b>Temperature: {temp_label}</b><br>"
                          f"Estimated arrival: {point['arrival'].strftime('%a %b %d, %I:%M %p')}<br>"
                          f"Rain chance: {rain if rain is not None else '—'}%<br>"
                          f"Wind: {wind if wind is not None else '—'} mph</div>")
            marker_html = (f"<div style='background:#fff;border:2px solid #c2410c;border-radius:16px;"
                           f"padding:5px 7px;box-shadow:0 2px 8px #0004;white-space:nowrap;"
                           f"font:700 12px Arial;color:#7c2d12'>{temp_label}</div>")
            folium.Marker([point["lat"], point["lon"]],
                          tooltip=f"{condition} · {temp_label}",
                          popup=folium.Popup(popup_html, max_width=270),
                          icon=folium.DivIcon(html=marker_html)).add_to(weather_map)
        folium.Marker(results["start_geo"][:2], tooltip="Start",
                      icon=folium.Icon(color="green", icon="play")).add_to(weather_map)
        folium.Marker(results["end_geo"][:2], tooltip="Destination",
                      icon=folium.Icon(color="red", icon="flag")).add_to(weather_map)
        weather_map.fit_bounds(weather_route, padding=(28, 28), max_zoom=11)
        st_folium(weather_map, use_container_width=True, height=590,
                  returned_objects=[], key="route_weather_map")
        st.markdown("#### Forecast timeline")
        rows = []
        for point in results["weather"]:
            wx = point["weather"] or {}
            rows.append({"Estimated arrival": point["arrival"].strftime("%a %I:%M %p"),
                         "Conditions": wx.get("condition") or "Unavailable",
                         "Temperature": f"{round(float(wx['temperature']))}°F" if wx.get("temperature") is not None else "—",
                         "Rain chance": f"{wx['precipitation']}%" if wx.get("precipitation") is not None else "—",
                         "Wind": f"{wx['wind']} mph" if wx.get("wind") is not None else "—"})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Forecasts by Open-Meteo. Forecast availability and accuracy vary by date and location.")

    with map_tab:
        route = results["route_points"]
        midpoint = route[len(route) // 2]
        map_obj = folium.Map(
            location=midpoint, zoom_start=7, control_scale=True, tiles="OpenStreetMap", prefer_canvas=True
        )
        folium.PolyLine(
            route, color="#ffffff", weight=13, opacity=0.95,
            tooltip="Driving route",
        ).add_to(map_obj)
        folium.PolyLine(
            route, color="#c2410c", weight=7, opacity=1.0,
            tooltip="Driving route",
        ).add_to(map_obj)
        folium.Marker(
            results["start_geo"][:2],
            tooltip=f"Start: {results['start_geo'][2]}",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(map_obj)
        folium.Marker(
            results["end_geo"][:2],
            tooltip=f"Destination: {results['end_geo'][2]}",
            icon=folium.Icon(color="red", icon="flag"),
        ).add_to(map_obj)

        for checkpoint in results["weather"]:
            forecast = checkpoint["weather"] or {}
            temp = forecast.get("temperature")
            temp_label = f"{round(float(temp))}°F" if temp is not None else "—°"
            condition = forecast.get("condition") or "Weather unavailable"
            popup = (f"<b>{html.escape(str(condition))}</b><br>"
                     f"Temperature: {temp_label}<br>"
                     f"Estimated arrival: {checkpoint['arrival'].strftime('%a %b %d, %I:%M %p')}")
            chip = (f"<div style='background:#fff;border:2px solid #2563eb;border-radius:14px;"
                    f"padding:4px 6px;box-shadow:0 2px 7px #0004;white-space:nowrap;"
                    f"font:700 11px Arial;color:#1e3a8a'>{temp_label}</div>")
            folium.Marker(
                [checkpoint["lat"], checkpoint["lon"]],
                tooltip=f"{condition} · {temp_label}",
                popup=folium.Popup(popup, max_width=260),
                icon=folium.DivIcon(html=chip),
            ).add_to(map_obj)

        for number, temple in enumerate(temples, start=1):
            popup = (
                f"<b>{html.escape(temple['name'])}</b><br>"
                f"Off route: {temple['off_route_miles']} mi<br>"
                f"Hours: {html.escape(temple['google_hours'] or temple['hours_status'])}<br>"
                f'<a href="{html.escape(temple["gmaps_url"], quote=True)}" target="_blank" '
                f'rel="noopener">Google Maps ↗</a>'
            )
            folium.Marker(
                [temple["lat"], temple["lon"]],
                tooltip=f"{number}. {temple['name']}",
                popup=folium.Popup(popup, max_width=320),
                icon=folium.Icon(color="orange", icon="home"),
            ).add_to(map_obj)

        map_obj.fit_bounds(route, padding=(30, 30), max_zoom=11)
        st_folium(map_obj, use_container_width=True, height=680, returned_objects=[], key="temple_route_map")

    st.caption(
        "Data notes: routes by OpenRouteService; temple locations by OpenStreetMap; "
        "weather by Open-Meteo; temple schedules by Google Places when available. "
        "Weekly schedules may not include festival, holiday or special-event closures."
    )
else:
    st.markdown(
        """
        <div style="text-align:center;padding:35px 18px;color:#64748b">
          <div style="font-size:3rem">🛣️</div>
          <h3>Make the journey part of the experience</h3>
          <p>Enter your origin and destination above to discover temples, check detours,
          and see weather estimates along the route.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
