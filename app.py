import math
import urllib.parse
import folium
from geopy.distance import geodesic
import openrouteservice
import pyproj
import requests
from shapely.geometry import LineString, Point
from shapely.ops import transform
import streamlit as st
from streamlit_folium import st_folium

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Hindu Temple Route Finder",
    page_icon="🛕",
    layout="wide",
)

# --- INITIALIZE API CLIENT ---
try:
    ORS_KEY = st.secrets["ORS_API_KEY"]
    ors_client = openrouteservice.Client(key=ORS_KEY)
except Exception:
    st.error(
        "⚠️ Missing `ORS_API_KEY` in `.streamlit/secrets.toml` or Streamlit Cloud Secrets."
    )
    st.stop()


# --- HELPER FUNCTIONS ---

@st.cache_data(ttl=3600)
def geocode_location(place_name: str):
    """Converts a city, address, or landmark into (lat, lon) using OpenRouteService Pelias."""
    try:
        res = ors_client.pelias_search(text=place_name, size=1)
        features = res.get("features", [])
        if features:
            coords = features[0]["geometry"]["coordinates"]  # [lon, lat]
            label = features[0]["properties"].get("label", place_name)
            return float(coords[1]), float(coords[0]), label
    except Exception as e:
        st.error(f"Geocoding API error: {e}")
    return None





@st.cache_data(ttl=3600)
def get_route_geometry(start_coords, end_coords):
    """Fetches driving route polyline, total distance (miles), and duration (mins) from ORS."""
    # ORS expects [lon, lat]
    coords = [[start_coords[1], start_coords[0]], [end_coords[1], end_coords[0]]]
    route = ors_client.directions(
        coordinates=coords,
        profile="driving-car",
        format="geojson",
    )
    geometry = route["features"][0]["geometry"]["coordinates"]  # List of [lon, lat]
    summary = route["features"][0]["properties"]["summary"]
    distance_miles = summary["distance"] * 0.000621371
    duration_mins = summary["duration"] / 60.0
    # Convert geometry to (lat, lon) for Folium
    lat_lon_points = [(pt[1], pt[0]) for pt in geometry]
    return lat_lon_points, distance_miles, duration_mins


def create_route_corridor(lat_lon_points, buffer_miles):
    """Creates a spatial polygon buffer around the driving route in miles."""
    # Downsample points slightly for fast Overpass bounding & buffering on long routes
    step = max(1, len(lat_lon_points) // 300)
    sampled_pts = lat_lon_points[::step]
    if sampled_pts[-1] != lat_lon_points[-1]:
        sampled_pts.append(lat_lon_points[-1])

    line = LineString([(lon, lat) for lat, lon in sampled_pts])

    # Project WGS84 (degrees) -> Web Mercator (meters) -> Buffer -> Back to WGS84
    wgs84 = pyproj.CRS("EPSG:4326")
    mercator = pyproj.CRS("EPSG:3857")
    project_to_m = pyproj.Transformer.from_crs(
        wgs84, mercator, always_xy=True
    ).transform
    project_to_deg = pyproj.Transformer.from_crs(
        mercator, wgs84, always_xy=True
    ).transform

    line_m = transform(project_to_m, line)
    # Approximate latitude scale adjustment for Web Mercator buffer
    avg_lat = sum(p[0] for p in sampled_pts) / len(sampled_pts)
    lat_correction = 1.0 / math.cos(math.radians(avg_lat))
    buffer_meters = buffer_miles * 1609.34 * lat_correction

    corridor_m = line_m.buffer(buffer_meters)
    corridor_deg = transform(project_to_deg, corridor_m)
    return corridor_deg, sampled_pts


@st.cache_data(ttl=3600)
def fetch_temples_along_route(sampled_pts, buffer_miles):
    """Queries OpenStreetMap Overpass API strictly within buffer_miles of the route polyline."""
    hosts = [
        "overpass-api.de",
        "overpass.kumi.systems",
        "maps.mail.ru/osm/tools/overpass"
    ]
    endpoints = [f"https://{host}/api/interpreter" for host in hosts]

    headers = {
        "User-Agent": "HinduTempleRouteFinder/1.0",
        "Accept": "application/json"
    }

    # Sample ~40 evenly spaced points along the route so the Overpass query stays tiny & fast
    step = max(1, len(sampled_pts) // 40)
    way_pts = sampled_pts[::step]
    if way_pts[-1] != sampled_pts[-1]:
        way_pts.append(sampled_pts[-1])

    # Add a 15% safety margin to the radius so no temples near the edge are missed
    radius_meters = int(buffer_miles * 1609.34 * 1.15)

    # Format coordinates as: lat1,lon1,lat2,lon2,...
    coord_str = ",".join([f"{round(lat, 4)},{round(lon, 4)}" for lat, lon in way_pts])

    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="place_of_worship"]["religion"="hindu"](around:{radius_meters},{coord_str});
      way["amenity"="place_of_worship"]["religion"="hindu"](around:{radius_meters},{coord_str});
    );
    out center tags;
    """

    last_error = None
    for url in endpoints:
        try:
            resp = requests.post(url, data={"data": query}, headers=headers, timeout=30)
            resp.raise_for_status()
            if not resp.text.strip().startswith("{"):
                raise ValueError(f"Non-JSON response from {url}")
            return resp.json().get("elements", [])
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"All Overpass servers failed. Last error: {last_error}")





def calculate_off_route_distance(temple_lat, temple_lon, route_points):
    """Finds the closest point on the driving route to the temple and returns miles."""
    min_dist = float("inf")
    closest_idx = 0
    for idx, (r_lat, r_lon) in enumerate(route_points):
        # Quick Euclidean filter before accurate geodesic calculation
        if abs(r_lat - temple_lat) < 1.5 and abs(r_lon - temple_lon) < 1.5:
            d = geodesic((temple_lat, temple_lon), (r_lat, r_lon)).miles
            if d < min_dist:
                min_dist = d
                closest_idx = idx
    # Estimate progress percentage along the route
    progress_pct = int((closest_idx / max(1, len(route_points) - 1)) * 100)
    return round(min_dist, 1), progress_pct


def format_address(tags):
    """Constructs a clean address string from OSM tags."""
    parts = [
        tags.get("addr:housenumber", ""),
        tags.get("addr:street", ""),
        tags.get("addr:city", ""),
        tags.get("addr:state", ""),
        tags.get("addr:postcode", ""),
    ]
    addr = " ".join([p for p in parts if p]).strip()
    return addr if addr else "Address details in map link"


# --- USER INTERFACE ---

st.title("🛕 Hindu Temple Route Finder")
st.markdown(
    "Find Indian & Hindu temples along your driving route to decide if a detour is worth taking."
)

# Input Form
with st.container(border=True):
    col1, col2, col3, col4 = st.columns([3, 3, 2, 1.5])
    with col1:
        origin_input = st.text_input(
            "From (Origin)", placeholder="e.g., Harrisburg, PA"
        )
    with col2:
        dest_input = st.text_input(
            "To (Destination)", placeholder="e.g., Edison, NJ"
        )
    with col3:
        mile_range = st.selectbox(
            "Max Detour Range (Miles)",
            options=[5, 10, 15, 20, 25, 35, 40, 45, 50],
            index=1,  # Defaults to 10 miles
        )
    with col4:
        st.write("")  # Vertical alignment spacer
        st.write("")
        search_clicked = st.button(
            "🔍 Search Temples", type="primary", use_container_width=True
        )

# Initialize Session State so results persist across clicks
if "search_results" not in st.session_state:
    st.session_state.search_results = None

# Execute Search
if search_clicked:
    if not origin_input or not dest_input:
        st.warning("Please enter both a **From** and **To** destination.")
    else:
        with st.spinner("Calculating route and scanning for Hindu temples..."):
            start_geo = geocode_location(origin_input)
            end_geo = geocode_location(dest_input)

            if not start_geo:
                st.error(f"Could not find origin location: **{origin_input}**")
            elif not end_geo:
                st.error(
                    f"Could not find destination location: **{dest_input}**"
                )
            else:
                try:
                    route_pts, total_miles, total_mins = get_route_geometry(
                        (start_geo[0], start_geo[1]), (end_geo[0], end_geo[1])
                    )
                    corridor_poly, sampled_pts = create_route_corridor(
                        route_pts, mile_range
                    )
                    raw_temples = fetch_temples_along_route(sampled_pts, mile_range)

                    filtered_temples = []
                    seen_names = set()

                    for el in raw_temples:
                        tags = el.get("tags", {})
                        name = (
                            tags.get("name")
                            or tags.get("name:en")
                            or "Unnamed Hindu Temple"
                        )

                        # Get coordinates (node vs way/relation center)
                        t_lat = el.get("lat") or el.get("center", {}).get("lat")
                        t_lon = el.get("lon") or el.get("center", {}).get("lon")
                        if not t_lat or not t_lon:
                            continue

                        # Check if temple lies inside our exact route corridor
                        if corridor_poly.contains(Point(t_lon, t_lat)):
                            off_route_miles, progress_pct = (
                                calculate_off_route_distance(
                                    t_lat, t_lon, sampled_pts
                                )
                            )
                            if off_route_miles <= mile_range:
                                # Deduplicate overlapping nodes/ways with same name
                                dedup_key = f"{name.lower()}_{round(t_lat, 3)}"
                                if dedup_key in seen_names:
                                    continue
                                seen_names.add(dedup_key)

                                # Build direct Google Maps link for live hours & navigation
                                encoded_query = urllib.parse.quote_plus(
                                    f"{name} {t_lat},{t_lon}"
                                )
                                gmaps_url = f"https://www.google.com/maps/search/?api=1&query={encoded_query}"

                                filtered_temples.append({
                                    "name": name,
                                    "lat": t_lat,
                                    "lon": t_lon,
                                    "off_route_miles": off_route_miles,
                                    "est_extra_mins": int(
                                        round(off_route_miles * 2 * 1.5)
                                    ),  # Round-trip detour estimate
                                    "progress_pct": progress_pct,
                                    "hours": tags.get("opening_hours", None),
                                    "phone": tags.get("phone")
                                    or tags.get("contact:phone"),
                                    "website": tags.get("website")
                                    or tags.get("contact:website"),
                                    "deity": tags.get("deity"),
                                    "denomination": tags.get("denomination"),
                                    "address": format_address(tags),
                                    "gmaps_url": gmaps_url,
                                })

                    # Sort temples in the order they appear along the route
                    filtered_temples.sort(key=lambda x: x["progress_pct"])
                    st.session_state.search_results = {
                        "start_geo": start_geo,
                        "end_geo": end_geo,
                        "route_pts": route_pts,
                        "total_miles": round(total_miles, 1),
                        "total_hours": round(total_mins / 60, 1),
                        "mile_range": mile_range,
                        "temples": filtered_temples,
                    }
                except Exception as e:
                    st.error(f"An error occurred while searching: {e}")

# --- DISPLAY RESULTS ---

if st.session_state.search_results:
    res = st.session_state.search_results
    temples = res["temples"]

    # Route Summary Banner
    st.success(
        f"Route: {res['total_miles']} miles (~{res['total_hours']} hrs) | "
        f"Found {len(temples)} Hindu temple(s) within {res['mile_range']} miles of your route."
    )

    # Split Layout: List View on Left, Map View on Right
    list_col, map_col = st.columns([1.1, 1.3], gap="large")

    with list_col:
        st.subheader(f"📋 Temple List ({len(temples)})")
        if not temples:
            st.info(
                "No Hindu temples found within this range on OpenStreetMap. "
                "Try increasing the Max Detour Range to 25 or 50 miles."
            )
        else:
            for idx, t in enumerate(temples, start=1):
                with st.container(border=True):
                    st.markdown(f"### {idx}. {t['name']}")
                    st.caption(
                        f"📍 {t['address']} • {t['progress_pct']}% along your trip"
                    )

                    # Detour Impact Metric
                    st.markdown(
                        f"Detour Impact: {t['off_route_miles']} mi off highway "
                        f"(~+{t['est_extra_mins']} mins round-trip detour)"
                    )

                    # Opening & Closing Timings
                    if t["hours"]:
                        st.markdown(f"🕒 Open/Close Timings: {t['hours']}")
                    else:
                        st.markdown(
                            "🕒 Timings: Not listed in map database — "
                            "Check Live Hours on Google Maps"
                        )

                    # Extra Temple Details (Deity / Phone / Website)
                    details = []
                    if t["deity"]:
                        details.append(f"Deity: {t['deity'].title()}")
                    if t["phone"]:
                        details.append(f"📞 {t['phone']}")
                    if details:
                        st.markdown(" | ".join(details))

                    # Action Buttons
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        st.link_button(
                            "🗺️ Open in Google Maps",
                            t["gmaps_url"],
                            use_container_width=True,
                        )
                    with btn_col2:
                        if t["website"]:
                            st.link_button(
                                "🌐 Temple Website",
                                t["website"],
                                use_container_width=True,
                            )

    with map_col:
        st.subheader("🗺️ Route & Temple Map")
        # Center map at midpoint of route
        mid_idx = len(res["route_pts"]) // 2
        center_lat, center_lon = res["route_pts"][mid_idx]
        m = folium.Map(location=[center_lat, center_lon], zoom_start=8)

        # Draw Driving Route Line
        folium.PolyLine(
            res["route_pts"],
            color="#2563EB",
            weight=5,
            opacity=0.8,
            tooltip="Main Driving Route",
        ).add_to(m)

        # Origin & Destination Pins
        folium.Marker(
            [res["start_geo"][0], res["start_geo"][1]],
            popup=f"Start: {res['start_geo'][2]}",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(m)

        folium.Marker(
            [res["end_geo"][0], res["end_geo"][1]],
            popup=f"Destination: {res['end_geo'][2]}",
            icon=folium.Icon(color="red", icon="stop"),
        ).add_to(m)

        # Temple Pins
        for idx, t in enumerate(temples, start=1):
            hours_text = (
                t["hours"] if t["hours"] else "Click link for live hours"
            )
            popup_html = f"""
            <div style="font-family: sans-serif; min-width: 180px;">
                <strong>{idx}. {t['name']}</strong><br>
                <span>+{t['off_route_miles']} mi off route (~+{t['est_extra_mins']} min)</span><br>
                <span>Hours: {hours_text}</span><br><br>
                <a href="{t['gmaps_url']}" target="_blank">Open in Google Maps ↗</a>
            </div>
            """
            folium.Marker(
                [t["lat"], t["lon"]],
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{idx}. {t['name']} ({t['off_route_miles']} mi off route)",
                icon=folium.Icon(color="orange", icon="star"),
            ).add_to(m)

        # Auto-fit map bounds to route
        m.fit_bounds([
            [res["start_geo"][0], res["start_geo"][1]],
            [res["end_geo"][0], res["end_geo"][1]],
        ])
        st_folium(m, width=None, height=620, returned_objects=[])
