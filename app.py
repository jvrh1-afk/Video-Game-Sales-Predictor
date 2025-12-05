from pathlib import Path
import sys
import requests
import streamlit as st
import pandas as pd

# ---------- Databricks Serving Endpoint Config ----------
DATABRICKS_HOST = "https://dbc-2113c2bf-7735.cloud.databricks.com"
ENDPOINT_NAME = "test1"
API_URL = f"{DATABRICKS_HOST}/serving-endpoints/{ENDPOINT_NAME}/invocations"

# ---------- Token (YOU fill this in) ----------
# IMPORTANT: Paste your Databricks token BETWEEN the quotes
DATABRICKS_TOKEN = st.secrets["DATABRICKS_TOKEN"]


# Optional debug (you can delete later)
st.write("Token loaded?", bool(DATABRICKS_TOKEN))

# ---------- Model metrics (from MLflow – update if you want) ----------
BEST_R2 = 0.0917  # Replace with your best R² from MLflow if you like
BEST_MAE = 0.5206  # Replace with your best MAE (millions of units)

# ---------- Page config ----------
st.set_page_config(
    page_title="Video Game Sales Analytics",
    page_icon="🎮",
    layout="wide"
)

# ---------- Basic info ----------
st.caption(f"PYTHON: {sys.executable}")

APP_DIR = Path(__file__).parent

# ---------- Simple CSS for nicer visuals ----------
st.markdown(
    """
    <style>
    .big-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 0.95rem;
        color: #666666;
        margin-bottom: 1.5rem;
    }
    .card {
        padding: 1rem 1.2rem;
        border-radius: 0.8rem;
        border: 1px solid #e0e0e0;
        background-color: #fafafa;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Data loading (cached) ----------
@st.cache_data
def load_data():
    """Load the video game sales dataset."""
    local = APP_DIR / "vgsales.csv"
    src = local if local.exists() else Path("/mnt/data/vgsales.csv")
    df = pd.read_csv(
        src,
        usecols=["Name", "Platform", "Genre", "Publisher", "Year", "Global_Sales"]
    ).dropna()
    df["Year"] = df["Year"].astype(int)
    return df

# ---------- Small helpers ----------
def safe_index(options, value, default=0):
    """Return index of value in options if present, else default."""
    try:
        return options.index(value)
    except ValueError:
        return default

# ---------- Main data + feature stats ----------
df = load_data()
metrics = {"r2": BEST_R2, "mae": BEST_MAE}

# ---- Feature engineering stats to match the Databricks model ----
platform_means = df.groupby("Platform")["Global_Sales"].mean()
genre_means = df.groupby("Genre")["Global_Sales"].mean()


def build_feature_record(platform: str, genre: str, publisher: str, year: int) -> dict:
    """
    Build the full feature record expected by the Databricks model:
    Platform, Genre, Publisher, Year, Game_Age, Platform_Popularity, Genre_Popularity.
    """
    year = int(year)
    game_age = 2025 - year  # same logic you used in Databricks

    # Use the precomputed means; fall back to overall mean if key missing
    plat_pop = float(platform_means.get(platform, platform_means.mean()))
    gen_pop = float(genre_means.get(genre, genre_means.mean()))

    return {
        "Platform": platform,
        "Genre": genre,
        "Publisher": publisher,
        "Year": year,
        "Game_Age": game_age,
        "Platform_Popularity": plat_pop,
        "Genre_Popularity": gen_pop,
    }


# ---------- API prediction helper ----------
def predict_sales_via_api(platform: str, genre: str, publisher: str, year: int) -> float:
    """
    Call Databricks serving endpoint and return predicted global sales (in millions of units).
    Uses the full schema required by the endpoint:
    Platform, Genre, Publisher, Year, Game_Age, Platform_Popularity, Genre_Popularity.
    """
    if not DATABRICKS_TOKEN:
        raise RuntimeError("DATABRICKS_TOKEN is not set. Please add your token in app.py.")

    headers = {
        "Authorization": f"Bearer {DATABRICKS_TOKEN}",
        "Content-Type": "application/json",
    }

    # Build full feature dict with 7 inputs
    record = build_feature_record(platform, genre, publisher, year)

    # Match the model's expected schema: send as dataframe_records
    payload = {
        "dataframe_records": [record]
    }

    resp = requests.post(API_URL, headers=headers, json=payload, timeout=60)

    try:
        resp.raise_for_status()
    except Exception:
        # Show full Databricks error body in the app for debugging if needed
        raise RuntimeError(f"Databricks API error: {resp.text}")

    data = resp.json()
    return float(data["predictions"][0])


# ---------- UI HEADER ----------
st.markdown('<div class="big-title">🎮 Video Game Sales Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict global sales and compare what-if scenarios using the historical video game sales dataset.</div>',
    unsafe_allow_html=True
)

# Show model performance in "cards"
st.subheader("Model Performance")
mcol1, mcol2 = st.columns(2)

with mcol1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.metric("R² score", f"{metrics['r2']:.3f}")
    st.markdown('</div>', unsafe_allow_html=True)

with mcol2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.metric("MAE (millions of units)", f"{metrics['mae']:.3f}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

tab_pred, tab_scenarios = st.tabs([
    "🎮 Single Prediction",
    "📊 Scenario Explorer"
])

# ---------- TAB 1: Single Prediction ----------
with tab_pred:
    st.subheader("Single Game Sales Prediction")
    st.write(
        "Select a realistic combination of platform, genre, publisher, and year "
        "based on historical data, then generate a sales estimate."
    )

    # Use a form so it only runs when user clicks the button
    with st.form("single_prediction_form"):
        col_left, col_right = st.columns(2)

        with col_left:
            # Platform
            platform_choices = sorted(df["Platform"].unique().tolist())
            platform = st.selectbox(
                "Platform",
                platform_choices,
                index=safe_index(platform_choices, "PS4")
            )

            # Genre filtered by platform
            df_p = df[df["Platform"] == platform]
            genre_choices = sorted(df_p["Genre"].unique().tolist())
            genre = st.selectbox(
                "Genre",
                genre_choices,
                index=safe_index(genre_choices, "Action")
            )

        with col_right:
            # Publisher filtered by platform + genre
            df_pg = df_p[df_p["Genre"] == genre]
            publisher_choices = sorted(df_pg["Publisher"].unique().tolist())
            publisher = st.selectbox(
                "Publisher (valid for chosen platform & genre)",
                publisher_choices,
            )

            # Year bounded by available years for that platform/genre
            if len(df_pg):
                min_year, max_year = int(df_pg["Year"].min()), int(df_pg["Year"].max())
            else:
                min_year, max_year = int(df_p["Year"].min()), int(df_p["Year"].max())

            default_year = (
                2015 if min_year <= 2015 <= max_year else int((min_year + max_year) // 2)
            )
            year = st.slider("Release Year", min_year, max_year, default_year)

        submitted = st.form_submit_button("Predict Sales 🔮")

    # Everything below is outside the form
    if submitted:
        # Summary of chosen configuration
        st.markdown(
            f"**Configuration selected**  \n"
            f"🎮 **Platform:** {platform}  \n"
            f"🏷️ **Genre:** {genre}  \n"
            f"🏢 **Publisher:** {publisher}  \n"
            f"📅 **Year:** {year}"
        )

        try:
            pred = predict_sales_via_api(platform, genre, publisher, year)
            mae_val = metrics.get("mae", 0.0)
            lower = max(pred - mae_val, 0.0)
            upper = pred + mae_val

            copies = int(pred * 1_000_000)

            st.success(
                f"Estimated Global Sales: **{pred:.2f} million units** "
                f"(≈ {copies:,} copies)"
            )

            # Confidence range (using MAE from MLflow)
            st.info(
                f"Model confidence range (± MAE): **{lower:.2f} – {upper:.2f} million units** "
                f"(using MAE ≈ {mae_val:.2f})."
            )

            # Data scarcity warning
            hist_df = df[
                (df["Platform"] == platform) &
                (df["Genre"] == genre) &
                (df["Publisher"] == publisher)
            ]
            hist_count = len(hist_df)

            if hist_count == 0:
                st.warning(
                    "⚠️ There are **no historical games** in the dataset for this exact "
                    "Platform + Genre + Publisher combination. The prediction may be unreliable."
                )
            elif hist_count < 3:
                st.warning(
                    f"⚠️ There are only **{hist_count} historical game(s)** matching this "
                    "Platform + Genre + Publisher. Interpret this prediction with caution."
                )
            else:
                st.caption(
                    f"Historical data count for this combination: **{hist_count} games**."
                )

            # Most similar historical game card
            if hist_count > 0:
                similar = hist_df.copy()
                similar["year_diff"] = (similar["Year"] - int(year)).abs()
                similar = similar.sort_values(
                    ["year_diff", "Global_Sales"], ascending=[True, False]
                )
                best = similar.iloc[0]

                st.markdown("#### 📚 Most Similar Historical Game")
                st.markdown(
                    f"**{best['Name']}**  \n"
                    f"- Platform: {best['Platform']}  \n"
                    f"- Genre: {best['Genre']}  \n"
                    f"- Publisher: {best['Publisher']}  \n"
                    f"- Year: {int(best['Year'])}  \n"
                    f"- Actual Global Sales: **{best['Global_Sales']:.2f} million units**"
                )

            # Download prediction as CSV
            result_df = pd.DataFrame([{
                "Platform": platform,
                "Genre": genre,
                "Publisher": publisher,
                "Year": int(year),
                "Predicted_Global_Sales_millions": pred,
                "Lower_Confidence_Bound_millions": lower,
                "Upper_Confidence_Bound_millions": upper,
                "MAE_millions": mae_val
            }])
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download this prediction as CSV",
                data=csv_bytes,
                file_name="single_game_prediction.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error("Prediction failed (API error)")
            st.write(e)

# ---------- TAB 2: Scenario Explorer ----------
with tab_scenarios:
    st.subheader("What-If Scenario Explorer")
    st.write(
        "Start from a baseline game configuration, then compare how predicted sales "
        "change across platforms and release years."
    )

    scen_platform = st.selectbox(
        "Baseline Platform",
        sorted(df["Platform"].unique()),
        key="scen_platform"
    )
    scen_genre = st.selectbox(
        "Baseline Genre",
        sorted(df["Genre"].unique()),
        key="scen_genre"
    )
    scen_publisher = st.selectbox(
        "Baseline Publisher",
        sorted(df["Publisher"].unique()),
        key="scen_publisher"
    )
    scen_year = st.slider(
        "Baseline Release Year",
        int(df["Year"].min()),
        int(df["Year"].max()),
        2010,
        key="scen_year"
    )

    base = pd.DataFrame([{
        "Platform": scen_platform,
        "Genre": scen_genre,
        "Publisher": scen_publisher,
        "Year": scen_year
    }])

    if st.button("Run Scenario Comparison", key="run_scenarios"):
        try:
            scenarios = []

            # Baseline
            base_pred = predict_sales_via_api(
                scen_platform, scen_genre, scen_publisher, scen_year
            )
            scenarios.append({
                "Scenario": "Baseline",
                **base.iloc[0].to_dict(),
                "Predicted_Global_Sales": base_pred
            })

            # Try other platforms (limit to 5 alt platforms)
            for p in sorted(df["Platform"].unique())[:5]:
                if p == scen_platform:
                    continue
                pred = predict_sales_via_api(
                    p, scen_genre, scen_publisher, scen_year
                )
                scenarios.append({
                    "Scenario": f"Platform → {p}",
                    "Platform": p,
                    "Genre": scen_genre,
                    "Publisher": scen_publisher,
                    "Year": scen_year,
                    "Predicted_Global_Sales": pred
                })

            # Earlier/later release years
            for y in [scen_year - 5, scen_year + 5]:
                if df["Year"].min() <= y <= df["Year"].max():
                    pred = predict_sales_via_api(
                        scen_platform, scen_genre, scen_publisher, y
                    )
                    scenarios.append({
                        "Scenario": f"Year → {y}",
                        "Platform": scen_platform,
                        "Genre": scen_genre,
                        "Publisher": scen_publisher,
                        "Year": y,
                        "Predicted_Global_Sales": pred
                    })

            result_df = pd.DataFrame(scenarios)
            st.subheader("Scenario Comparison")
            st.dataframe(result_df)

            # Similar historical games
            st.subheader("Similar Historical Games")
            similar = df[
                (df["Platform"] == scen_platform) &
                (df["Genre"] == scen_genre) &
                (df["Year"].between(scen_year - 2, scen_year + 2))
            ].copy()

            if similar.empty:
                st.write("No similar games found in dataset.")
            else:
                st.write(f"Found {len(similar)} similar games:")
                st.dataframe(
                    similar[["Name", "Platform", "Genre", "Publisher", "Year", "Global_Sales"]]
                    .sort_values("Global_Sales", ascending=False)
                    .head(10)
                )

        except Exception as e:
            st.error("Scenario prediction failed (API error)")
            st.write(e)







