import math
import unicodedata
from datetime import datetime, timedelta, timezone
from io import BytesIO

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="NBA Odds Lab", page_icon="🏀", layout="wide")
BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
STATS = "https://basketball-data.billmill.org/nba/stats"
MARKETS = "player_points,player_points_alternate"


def name_key(name):
    name = unicodedata.normalize("NFKD", str(name)).casefold()
    return "".join(c for c in name if c.isalnum() and not unicodedata.combining(c))


def implied(price):
    return 100 * (abs(price) if price < 0 else 100) / (abs(price) + 100)


def api_get(path, key, **params):
    try:
        r = requests.get(BASE + path, params={"apiKey": key, **params}, timeout=25)
    except requests.RequestException:
        raise RuntimeError("Odds API connection failed.") from None
    if not r.ok:
        raise RuntimeError(f"Odds API HTTP {r.status_code}. Check key, credits or access.")
    return r.json()


@st.cache_data(ttl=300, show_spinner=False, max_entries=32)
def get_odds(key):
    now = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    events = api_get("/events", key, commenceTimeFrom=now.strftime(fmt),
                     commenceTimeTo=(now + timedelta(hours=24)).strftime(fmt))
    rows = []
    for event in events:
        game = api_get(f"/events/{event['id']}/odds", key, bookmakers="fanduel",
                       markets=MARKETS, oddsFormat="american")
        for book in game.get("bookmakers", []):
            if book.get("key") != "fanduel":
                continue
            for market in book.get("markets", []):
                if market.get("key") not in MARKETS.split(","):
                    continue
                for item in market.get("outcomes", []):
                    if item.get("name", "").lower() != "over" or not item.get("description"):
                        continue
                    try:
                        line, price = float(item["point"]), int(item["price"])
                        if not math.isfinite(line) or line < 0 or abs(price) < 100:
                            continue
                    except (KeyError, ValueError, TypeError, OverflowError):
                        continue
                    rows.append({"Player": item["description"], "Key": name_key(item["description"]),
                                 "Required": math.floor(line) + 1, "Line": line, "Odds": price,
                                 "Implied %": round(implied(price), 2),
                                 "Game": f"{event['away_team']} @ {event['home_team']}",
                                 "Event": event["id"], "Updated UTC": market.get("last_update")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("Odds", ascending=False).drop_duplicates(["Key", "Event", "Line"])


def load_table(table, year):
    response = requests.get(f"{STATS}/{table}/season={year}/data.parquet", timeout=30)
    response.raise_for_status()
    return pd.read_parquet(BytesIO(response.content), engine="pyarrow")


@st.cache_data(ttl=1800, show_spinner=False)
def get_averages():
    now = datetime.now(timezone.utc)
    year = now.year + int(now.month >= 10)
    season = f"{year-1}-{year%100:02d}"
    try:
        stats = load_table("player_season_stats", year)
        names = load_table("player_seasons", year)
        stats = stats.loc[stats["season_type"].eq("regular_season")].copy()
        for col in ["gp", "pts"]:
            stats[col] = pd.to_numeric(stats[col], errors="coerce")
        stats = stats.loc[stats["gp"].gt(0)].merge(names[["player_id", "name"]], on="player_id")
        df = pd.DataFrame({"Key": stats["name"].map(name_key), "Average": stats["pts"] / stats["gp"],
                           "Games Played": stats["gp"]})
        df = clean_stats(df)
        return df, f"NBA daily dataset • {season}"
    except Exception as error:
        first = type(error).__name__
    try:
        from nba_api.stats.endpoints import leaguedashplayerstats
        stats = leaguedashplayerstats.LeagueDashPlayerStats(season=season,
                    season_type_all_star="Regular Season", per_mode_detailed="PerGame",
                    timeout=20).get_data_frames()[0]
        df = pd.DataFrame({"Key": stats["PLAYER_NAME"].map(name_key), "Average": stats["PTS"],
                           "Games Played": stats["GP"]})
        return clean_stats(df), f"Official NBA API • {season}"
    except Exception as error:
        raise RuntimeError(f"NBA statistics unavailable (daily: {first}; official: {type(error).__name__}).") from None


def clean_stats(df):
    for col in ["Average", "Games Played"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Average", "Games Played"])
    df = df.loc[df["Games Played"].gt(0) & df["Key"].ne("")].copy()
    if df.empty:
        raise ValueError("No season statistics")
    return df.sort_values("Games Played", ascending=False).drop_duplicates("Key")


st.title("🏀 NBA Odds Lab")
st.caption("FanDuel player points and season averages")
key = st.sidebar.text_input("Odds API Key", type="password").strip()
margin = st.sidebar.slider("Points below season average", 0, 15, 5)
if st.button("Analyze NBA Games", type="primary"):
    if not key:
        st.error("Enter your Odds API key in the sidebar.")
        st.stop()
    try:
        with st.spinner("Loading NBA averages..."):
            averages, source = get_averages()
        with st.spinner("Loading FanDuel odds..."):
            odds = get_odds(key)
        if odds.empty:
            st.info("No FanDuel player points lines found for the next 24 hours.")
            st.stop()
        data = odds.merge(averages, on="Key", how="inner", validate="many_to_one")
        if data.empty:
            st.warning("No player names matched the current season statistics.")
            st.stop()
        data["Margin"] = data["Average"] - data["Required"]
        data = data.loc[data["Margin"].ge(margin)].copy()
        data = data.sort_values(["Required", "Odds"], ascending=False).drop_duplicates(["Key", "Event"])
        data = data.sort_values("Implied %", ascending=False)
        data["Average"] = data["Average"].round(2)
        data["Margin"] = data["Margin"].round(2)
        st.caption(source)
        st.metric("Matching players", len(data))
        if data.empty:
            st.info("No available lines meet your selected scoring margin.")
        else:
            cols = ["Player", "Average", "Required", "Margin", "Odds", "Implied %", "Games Played", "Game", "Updated UTC"]
            st.dataframe(data[cols], hide_index=True, use_container_width=True)
    except RuntimeError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Analysis failed: {type(error).__name__}. Check app logs.")
st.caption("Implied probability includes bookmaker margin. Season averages are not predictions. Injuries and lineups are not verified.")
