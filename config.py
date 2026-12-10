"""Boston ETA model configuration derived from Jan-Sep 2025 training tracks."""

BUOY_B = (42.3785, -70.78283333333333)
BUOY_B_RADIUS_NM = 6.17

# Candidate route bends are drawn from the densest training-track cells at the
# 6 h and 1-3 h lead bands; coordinates are (latitude, longitude).
WAYPOINTS = {
    "north_outer": (43.10, -69.45),
    "north_turn": (42.70, -70.35),
    "south_outer": (41.90, -69.70),
    "south_turn": (42.05, -70.00),
    "canal_east": (41.75, -70.55),
    "cape_bay_turn": (42.10, -70.45),
    "east_approach": (42.30, -70.30),
    "harbor_approach": (42.34, -70.55),
    "buoy_b": BUOY_B,
}

# Zone selection uses only the snapshot position.
ZONE_RULES = {
    "canal_south_of_lat": 42.05,
    "canal_west_of_lon": -70.45,
    "south_of_lat": 42.05,
    "north_of_lat": 42.55,
}

# All current candidate labels end at Buoy B. A Cape Cod Bay arrival endpoint
# will be added only with a corresponding harbor-box arrival label.
ROUTES = {
    "north": ["north_turn", "east_approach", "harbor_approach", "buoy_b"],
    "south": ["south_outer", "south_turn", "east_approach", "harbor_approach", "buoy_b"],
    "canal": ["cape_bay_turn", "east_approach", "harbor_approach", "buoy_b"],
    "direct": ["east_approach", "harbor_approach", "buoy_b"],
}

# Jan-Jul and Aug-Sep diagnostics informed skipping the `north_outer` and
# `canal_east` branches. Aug-Sep is exploratory now, not an independent
# validation set. These routes remain experimental pending a fresh split.

FEATURE_GROUPS = {
    "core": [
        "lat", "lon", "sog", "cog", "ping_age_min", "dist_straight_nm", "eta_base_h",
        "vessel_type", "length", "width", "draft",
    ],
    "route_distance": ["route_zone", "next_wp", "bearing_next_wp", "dist_route_nm", "eta_route_h"],
    "speed_trend": [
        "sog_avg_1h", "sog_avg_3h", "sog_change_1h", "sog_track_1h",
        "closing_speed_kn", "min_stopped_6h", "stopped_offshore",
    ],
}
