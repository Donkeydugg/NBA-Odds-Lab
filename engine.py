
import math
import unicodedata
from io import BytesIO
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"

STATS_BASE = "https://basketball-data.billmill.org/nba/stats"

MARKETS = "player_points,player_points_alternate"

ODDS_COLUMNS = [
    "Player",
    "Required",
    "Line",
    "Odds",
    "Implied %",
    "Market",
    "Game",
    "Start UTC",
    "Updated UTC"
]


def _name(value):
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.replace(".", "")
    return " ".join(text.split()).title()


def _implied(price):
    if price < 0:
        return round(
            100 * abs(price) / (abs(price) + 100), 2
        )

    return round(
        10000 / (price + 100), 2
    )


def _request(session, url, api_key, **params):
    try:
        response = session.get(
            url,
            params={"apiKey": api_key, **params},
            timeout=25
        )
    except requests.RequestException:
        raise RuntimeError(
            "Odds API connection failed."
        ) from None

    if response.status_code != 200:
        raise RuntimeError(
            f"Odds API error: {response.status_code}"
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

                    if not math.isfinite(line):
                        continue

                    if line < 0 or abs(price) < 100:
                        continue

                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    OverflowError
                ):
                    continue

                rows.append({
                    "Player": _name(
                        outcome["description"]
                    ),
                    "Required": math.floor(line) + 1,
                    "Line": line,
                    "Odds": price,
                    "Implied %": _implied(price),
                    "Market": market["key"],
                    "Game": (
                        f"{event.get('away_team', '')} @ "
                        f"{event.get('home_team', '')}"
                    ),
                    "Start UTC": event.get(
                        "commence_time"
                    ),
                    "Updated UTC": market.get(
                        "last_update"
                    )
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

    df = pd.DataFrame(
        rows,
        columns=ODDS_COLUMNS
    )

    if df.empty:
        return df

    return (
        df.sort_values(
            "Implied %",
            ascending=False
        )
        .drop_duplicates(
            ["Player", "Game", "Line"]
        )
        .reset_index(drop=True)
    )


def _current_season():

    now = datetime.now(timezone.utc)

    year = now.year + (
        1 if now.month >= 10 else 0
    )

    season = f"{year-1}-{year%100:02d}"

    return year, season


def _load_table(table, year):

    url = (
        f"{STATS_BASE}/{table}/"
        f"season={year}/data.parquet"
    )

    response = requests.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    return pd.read_parquet(
        BytesIO(response.content)
    )


def _daily_statistics():

    year, season = _current_season()

    stats = _load_table(
        "player_season_stats",
        year
    )

    names = _load_table(
        "player_seasons",
        year
    )

    stats = stats[
        stats["season_type"] == "regular_season"
    ].copy()

    for column in ["gp", "pts", "min"]:

        stats[column] = pd.to_numeric(
            stats[column],
            errors="coerce"
        )

    stats = stats.dropna(
        subset=["gp", "pts"]
    )

    stats = stats[
        stats["gp"] > 0
    ]

    df = stats.merge(
        names[["player_id", "name"]],
        on="player_id",
        how="inner"
    )

    df = df.dropna(
        subset=["name"]
    )

    df["Player"] = df["name"].map(_name)

    df["Average"] = (
        df["pts"] / df["gp"]
    ).round(1)

    df["Games Played"] = df["gp"]

    df["Minutes/Game"] = (
        df["min"] / df["gp"]
    ).round(1)

    df["Season"] = season

    df["Stats Source"] = "NBA Daily Dataset"

    return df[[
        "Player",
        "Average",
        "Games Played",
        "Minutes/Game",
        "Season",
        "Stats Source"
    ]]


def _official_statistics():

    from nba_api.stats.endpoints import (
        leaguedashplayerstats
    )

    year, season = _current_season()

    stats = (
        leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            season_type_all_star="Regular Season",
            per_mode_detailed="PerGame",
            timeout=20
        ).get_data_frames()[0]
    )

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

    df["Season"] = season

    df["Stats Source"] = "Official NBA API"

    return df


def _clean_statistics(df):

    for column in [
        "Average",
        "Games Played",
        "Minutes/Game"
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["Average", "Games Played"]
    )

    df = df[
        df["Games Played"] > 0
    ]

    if df.empty:
        raise RuntimeError(
            "No current NBA statistics available."
        )

    return (
        df.sort_values(
            "Games Played",
            ascending=False
        )
        .drop_duplicates("Player")
        .reset_index(drop=True)
    )


@st.cache_data(
    ttl=1800,
    show_spinner=False
)
def get_averages():

    try:

        df = _daily_statistics()

        return _clean_statistics(df)

    except Exception as first_error:

        print(
            "Daily statistics failed:",
            str(first_error)
        )

    try:

        df = _official_statistics()

        return _clean_statistics(df)

    except Exception as second_error:

        print(
            "Official statistics failed:",
            str(second_error)
        )

        raise RuntimeError(
            "Both NBA statistics providers "
            "are currently unavailable."
        ) from None
