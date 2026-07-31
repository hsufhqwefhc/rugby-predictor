import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Rugby Match Predictor", page_icon="🏉", layout="centered")





@st.cache_resource
def load_artifacts():
    with open(APP_DIR / "elo_ratings.json") as f:
        ratings = json.load(f)
    with open(APP_DIR / "model.pkl", "rb") as f:
        bundle = pickle.load(f)
    return ratings, bundle

ratings, bundle = load_artifacts()


model = bundle["model"]
scaler = bundle["scaler"]
feature_cols = bundle["feature_cols"]

teams = sorted(ratings.keys())

st.title("🏉 Rugby Test Match Predictor")
st.caption(
    "Predicts win / draw / loss probabilities for international rugby union test matches, "
    "based on Elo ratings built from ~150 years of results (1871-2023) for the ten Tier-1 nations."
)

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("Home team", teams, index=teams.index("New Zealand") if "New Zealand" in teams else 0)
with col2:
    away_options = [t for t in teams if t != home_team]
    away_team = st.selectbox("Away team", away_options, index=away_options.index("England") if "England" in away_options else 0)

c1, c2 = st.columns(2)
with c1:
    neutral = st.checkbox("Neutral venue", value=False, help="e.g. a World Cup match played at a neutral ground")
with c2:
    world_cup = st.checkbox("World Cup match", value=False)

st.divider()

elo_diff = ratings[home_team] - ratings[away_team]
features = pd.DataFrame([{
    "elo_diff": elo_diff,
    "is_neutral": int(neutral),
    "is_world_cup": int(world_cup),
}])[feature_cols]

probs = model.predict_proba(scaler.transform(features))[0]
prob_map = dict(zip(model.classes_, probs))

st.subheader(f"{home_team} vs {away_team}")
st.write(f"Elo ratings — **{home_team}**: {ratings[home_team]:.0f}  |  **{away_team}**: {ratings[away_team]:.0f}  "
         f"(diff {elo_diff:+.0f}{', neutral venue' if neutral else ', home advantage applies'})")

pc1, pc2, pc3 = st.columns(3)
pc1.metric(f"{home_team} win", f"{prob_map.get('home_win', 0) * 100:.1f}%")
pc2.metric("Draw", f"{prob_map.get('draw', 0) * 100:.1f}%")
pc3.metric(f"{away_team} win", f"{prob_map.get('away_win', 0) * 100:.1f}%")

st.bar_chart(
    pd.DataFrame(
        {"Probability": [prob_map.get("home_win", 0), prob_map.get("draw", 0), prob_map.get("away_win", 0)]},
        index=[f"{home_team} win", "Draw", f"{away_team} win"],
    )
)

with st.expander("Current Elo ratings — all teams"):
    ratings_df = pd.DataFrame(sorted(ratings.items(), key=lambda x: x[1], reverse=True), columns=["Team", "Elo rating"])
    st.dataframe(ratings_df, hide_index=True, use_container_width=True)

st.caption(
    "Model: multinomial logistic regression trained on pre-match Elo difference, venue, and World Cup context "
    "(75% test accuracy on 2015-2023 matches vs. a 59% always-predict-home-win baseline). "
    "See `notebooks/rugby_predictor.ipynb` for the full analysis."
)
