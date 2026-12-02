
import math
import unicodedata
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st
from nba_api.stats.endpoints import leaguedashplayerstats

BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
MARKETS = "player_points,player_points_alternate"

ODDS_COLUMNS = [
    "Player", "Required", "Line", "Odds",
    "Implied %", "Market", "Game",
    "Start UTC", "Updated UTC"
]


def _name(value):
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    return " ".join(text.replace(".", "").split()).title()


def _implied(price):
    if price < 0:
        return round(
            100 * abs(price) / (abs(price) + 100), 1
        )
    return round(100 * 100 / (price + 100), 1)


def _request(session, url, api_key, **params):
    try:
        response = session.get(
            url,
            params={"apiKey": api_key, **params},
            timeout=20
        )
    except requests.RequestException:
        raise RuntimeError(
            "Odds API connection failed."
        ) from None

    if response.status_code != 200:
        raise RuntimeError(
            f"Odds API returned HTTP {response.status_code}."
        )

    return response.json()


def _parse_event(event):
    rows = []

    for book in event.get("bookmakers", []):
        if book.get("key") != "fanduel":
            continue

        for market in book.get("markets", []):
            if market.get("key") not in MARKETS.split(","):
                continue

            for outcome in market.get("outcomes", []):
                if outcome.get("name", "").lower() != "over":
                    continue

                if not outcome.get("description"):
                    continue

                try:
                    line = float(outcome["point"])
                    price = int(outcome["price"])

                    if (
                        not math.isfinite(line)
                        or line < 0
                        or abs(price) < 100
                    ):
                        continue

                except (
                    KeyError, TypeError,
                    ValueError, OverflowError
                ):
                    continue

                rows.append({
                    "Player": _name(outcome["description"]),
                    "Required": math.floor(line) + 1,
                    "Line": line,
                    "Odds": price,
                    "Implied %": _implied(price),
                    "Market": market["key"],
                    "Game": (
                        f"{event.get('away_team', '')} @ "
                        f"{event.get('home_team', '')}"
                    ),
                    "Start UTC": event.get("commence_time"),
                    "Updated UTC": market.get("last_update")
                })

    return rows


@st.cache_data(
    ttl=120,
    show_spinner=False,
    max_entries=32
)
def get_odds(api_key):
    api_key = api_key.strip()

    if not api_key:
        raise ValueError("API key is required.")

    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=24)
    fmt = "%Y-%m-%dT%H:%M:%SZ"

    rows = []

    with requests.Session() as session:
        events = _request(
            session,
            f"{BASE}/events",
            api_key,
            commenceTimeFrom=now.strftime(fmt),
            commenceTimeTo=end.strftime(fmt)
        )

        for event in events:
            game = _request(
                session,
                f"{BASE}/events/{event['id']}/odds",
                api_key,
                bookmakers="fanduel",
                markets=MARKETS,
                oddsFormat="american"
            )

            rows.extend(_parse_event(game))

    df = pd.DataFrame(rows, columns=ODDS_COLUMNS)

    if df.empty:
        return df

    return (
        df.sort_values("Odds", ascending=False)
        .drop_duplicates(["Player", "Game", "Line"])
        .reset_index(drop=True)
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_averages():
    now = datetime.now(timezone.utc)

    year = now.year if now.month >= 10 else now.year - 1

    season = f"{year}-{(year + 1) % 100:02d}"

    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star="Regular Season",
        per_mode_detailed="PerGame",
        timeout=30
    ).get_data_frames()[0]

    df = stats[
        ["PLAYER_NAME", "PTS", "GP", "MIN"]
    ].copy()

    df.columns = [
        "Player",
        "Average",
        "Games Played",
        "Minutes/Game"
    ]

    df["Player"] = df["Player"].map(_name)

    for column in [
        "Average", "Games Played", "Minutes/Game"
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df = df.dropna(
        subset=["Average", "Games Played"]
    )

    df = df[df["Games Played"] > 0].copy()

    if df.empty:
        raise RuntimeError(
            "NBA season statistics unavailable."
        )

    df["Season"] = season

    return (
        df.sort_values(
            "Games Played", ascending=False
        )
        .drop_duplicates("Player")
        .reset_index(drop=True)
    )
