
import streamlit as st
import pandas as pd
from engine import get_odds, get_averages

st.set_page_config(
    page_title="NBA Odds Lab",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 NBA Odds Lab")
st.caption("FanDuel Player Points Analyzer")

api_key = st.sidebar.text_input(
    "Odds API Key",
    type="password"
)

margin = st.sidebar.slider(
    "Points below season average",
    0, 15, 5
)

if st.button("Analyze NBA Games", type="primary"):

    if not api_key:
        st.error("Enter your API key first.")
        st.stop()

    with st.spinner("Loading FanDuel odds..."):
        try:
            odds = get_odds(api_key)

            if odds.empty:
                st.warning("No available FanDuel lines.")
                st.stop()

            try:
                averages = get_averages()
            except Exception:
                st.warning("NBA averages unavailable.")
                st.dataframe(odds)
                st.stop()

            data = odds.merge(
                averages,
                on="Player",
                how="inner"
            )

            data["Margin"] = (
                data["Average"] - data["Required"]
            ).round(1)

            data = data[
                data["Margin"] >= margin
            ]

            data = data.sort_values(
                ["Player", "Required"],
                ascending=[True, False]
            ).drop_duplicates("Player")

            data = data.sort_values(
                "Margin",
                ascending=False
            )

            st.metric("Matching Players", len(data))

            st.subheader("Available Player Lines")
            st.dataframe(
                data,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Export Results",
                data.to_csv(index=False),
                "nba_odds.csv",
                "text/csv"
            )

        except Exception:
            st.error(
                "Unable to retrieve odds. "
                "Check your API key or API credits."
            )

st.caption(
    "Season averages are not guaranteed "
    "probabilities. Verify injuries and lineups."
)
