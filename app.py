
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Airbnb NYC | Price Intelligence",
    page_icon="🏙️",
    layout="wide"
)

# =========================================================
# LOAD MODEL AND DATA
# =========================================================

MODEL_PATH = Path("airbnb_price_model.pkl")
DATA_PATH = Path("AB_NYC_2019.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)

        selected_columns = [
            'neighbourhood_group',
            'neighbourhood',
            'latitude',
            'longitude',
            'room_type',
            'minimum_nights',
            'number_of_reviews',
            'reviews_per_month',
            'calculated_host_listings_count',
            'availability_365',
            'price'
        ]

        data = data[selected_columns].copy()
        data['reviews_per_month'] = data['reviews_per_month'].fillna(0)
        data = data[data['price'] > 0]

        return data

    return None

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

df = load_data()

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🏙️ Airbnb NYC")
st.sidebar.caption("Price Intelligence Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "💰 Prediction Studio",
        "📊 Data Explorer",
        "📈 Visualization",
        "🧠 Model Insights"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning powered Airbnb nightly price prediction "
    "using Polynomial Regression."
)

# =========================================================
# OVERVIEW
# =========================================================

if page == "🏠 Overview":

    st.title("🏙️ Airbnb NYC Price Intelligence")
    st.subheader("Predict. Explore. Understand.")

    st.write(
        "An interactive machine learning application that estimates "
        "Airbnb listing prices in New York City using listing details, "
        "location, availability and customer review information."
    )

    st.divider()

    st.header("Project Overview")

    st.write(
        """
        This application uses a **Polynomial Regression model** to estimate
        the nightly price of Airbnb properties in New York City.

        The model considers location, room type, listing availability,
        reviews and other property-related features.
        """
    )

    if df is not None:

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Listings", f"{len(df):,}")

        with col2:
            st.metric(
                "Neighbourhoods",
                df['neighbourhood'].nunique()
            )

        with col3:
            st.metric(
                "Boroughs",
                df['neighbourhood_group'].nunique()
            )

        with col4:
            st.metric(
                "Room Types",
                df['room_type'].nunique()
            )

    st.divider()

    st.header("Machine Learning Workflow")

    st.markdown("""
    **1. Data Collection**  
    NYC Airbnb dataset containing listing information.

    **2. Data Preprocessing**  
    Cleaning, feature selection and missing-value handling.

    **3. Feature Engineering**  
    Polynomial transformation of numerical features.

    **4. Encoding & Scaling**  
    StandardScaler for numerical features and OneHotEncoder
    for categorical features.

    **5. Model Training**  
    Degree-2 Polynomial Regression.

    **6. Prediction**  
    Estimate Airbnb nightly prices using listing details.
    """)

    st.divider()

    st.header("Model Information")

    col1, col2 = st.columns(2)

    with col1:
        st.info("Model: Polynomial Regression")

        st.write("Polynomial Degree: 2")

        st.write("Target Variable: Price")

        st.write("Prediction Unit: USD per night")

    with col2:
        st.success("Model Pipeline Loaded")

        st.write("Feature Scaling: StandardScaler")

        st.write("Categorical Encoding: OneHotEncoder")

        st.write("Framework: Scikit-learn")

    st.divider()

    st.subheader("Explore the Application")

    st.write(
        "Navigate to the Prediction Studio to estimate a listing price, "
        "or explore the dataset and visualizations."
    )

# =========================================================
# PREDICTION STUDIO
# =========================================================

elif page == "💰 Prediction Studio":

    st.title("💰 Prediction Studio")

    st.write(
        "Configure the Airbnb listing characteristics below "
        "to estimate its nightly price."
    )

    if df is None:

        st.error(
            "Dataset is required to load neighbourhood options. "
            "Place AB_NYC_2019.csv in the app directory."
        )
        st.stop()

    st.divider()

    st.header("📍 Location & Property")

    col1, col2 = st.columns(2)

    with col1:

        borough = st.selectbox(
            "Neighbourhood Group (Borough)",
            sorted(df['neighbourhood_group'].unique())
        )

        borough_neighbourhoods = sorted(
            df.loc[
                df['neighbourhood_group'] == borough,
                'neighbourhood'
            ].unique()
        )

        neighbourhood = st.selectbox(
            "Neighbourhood",
            borough_neighbourhoods
        )

        room_type = st.selectbox(
            "Room Type",
            sorted(df['room_type'].unique())
        )

    with col2:

        latitude = st.number_input(
            "Latitude",
            min_value=40.0,
            max_value=41.0,
            value=40.7300,
            step=0.0001,
            format="%.4f"
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-74.5,
            max_value=-73.0,
            value=-73.9500,
            step=0.0001,
            format="%.4f"
        )

    st.divider()

    st.header("🏠 Listing Characteristics")

    col1, col2, col3 = st.columns(3)

    with col1:

        minimum_nights = st.number_input(
            "Minimum Nights",
            min_value=1,
            max_value=3650,
            value=1,
            step=1
        )

        number_of_reviews = st.number_input(
            "Total Reviews",
            min_value=0,
            max_value=10000,
            value=10,
            step=1
        )

    with col2:

        reviews_per_month = st.number_input(
            "Reviews per Month",
            min_value=0.0,
            max_value=1000.0,
            value=1.0,
            step=0.1
        )

        calculated_host_listings_count = st.number_input(
            "Host Total Listings",
            min_value=1,
            max_value=10000,
            value=1,
            step=1
        )

    with col3:

        availability_365 = st.slider(
            "Availability (Days per Year)",
            min_value=0,
            max_value=365,
            value=180
        )

    st.divider()

    st.info(
        "💡 Enter realistic property details for a more meaningful prediction."
    )

    # -----------------------------------------------------
    # PREDICTION BUTTON
    # -----------------------------------------------------

    if st.button(
        "🚀 Predict Nightly Price",
        type="primary",
        use_container_width=True
    ):

        input_data = pd.DataFrame([{
            'neighbourhood_group': borough,
            'neighbourhood': neighbourhood,
            'latitude': latitude,
            'longitude': longitude,
            'room_type': room_type,
            'minimum_nights': minimum_nights,
            'number_of_reviews': number_of_reviews,
            'reviews_per_month': reviews_per_month,
            'calculated_host_listings_count':
                calculated_host_listings_count,
            'availability_365': availability_365
        }])

        prediction = model.predict(input_data)[0]

        st.divider()

        st.header("📊 Prediction Result")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Predicted Nightly Price",
                f"${prediction:,.2f}"
            )

        with col2:

            st.metric(
                "Property Type",
                room_type
            )

        with col3:

            st.metric(
                "Location",
                borough
            )

        st.success(
            f"Estimated Airbnb nightly price: ${prediction:,.2f}"
        )

        st.caption(
            "This is a machine-learning estimate, not a guaranteed "
            "market price. Predictions may be less reliable for unusual "
            "listings or prices outside the training data."
        )

        st.divider()

        st.subheader("Your Listing Configuration")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

# =========================================================
# DATA EXPLORER
# =========================================================

elif page == "📊 Data Explorer":

    st.title("📊 Dataset Explorer")

    if df is None:

        st.error("Dataset file not found.")
        st.stop()

    st.write(
        "Explore the Airbnb dataset used for training "
        "and understanding the prediction model."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Rows", f"{df.shape[0]:,}")

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric(
            "Average Price",
            f"${df['price'].mean():,.2f}"
        )

    with col4:
        st.metric(
            "Median Price",
            f"${df['price'].median():,.2f}"
        )

    st.divider()

    st.header("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("Filter Listings")

    selected_borough = st.selectbox(
        "Select Borough",
        ["All"] + sorted(df['neighbourhood_group'].unique())
    )

    if selected_borough == "All":

        filtered_df = df.copy()

    else:

        filtered_df = df[
            df['neighbourhood_group'] == selected_borough
        ]

    st.metric(
        "Filtered Listings",
        f"{len(filtered_df):,}"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.divider()

    st.header("Download Dataset")

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=csv_data,
        file_name="airbnb_filtered_data.csv",
        mime="text/csv",
        use_container_width=True
    )

# =========================================================
# VISUALIZATION
# =========================================================

elif page == "📈 Visualization":

    st.title("📈 Airbnb Data Visualization")

    if df is None:

        st.error("Dataset file not found.")
        st.stop()

    st.write(
        "Analyze pricing patterns, locations, room types "
        "and listing characteristics."
    )

    st.divider()

    # -----------------------------------------------------
    # PRICE DISTRIBUTION
    # -----------------------------------------------------

    st.header("💰 Price Distribution")

    fig = px.histogram(
        df,
        x="price",
        nbins=60,
        title="Distribution of Airbnb Prices",
        labels={"price": "Price (USD)"}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # PRICE BY ROOM TYPE
    # -----------------------------------------------------

    st.header("🏠 Price by Room Type")

    fig = px.box(
        df,
        x="room_type",
        y="price",
        color="room_type",
        title="Price Distribution Across Room Types"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # PRICE BY BOROUGH
    # -----------------------------------------------------

    st.header("📍 Price by Borough")

    fig = px.box(
        df,
        x="neighbourhood_group",
        y="price",
        color="neighbourhood_group",
        title="Airbnb Prices Across NYC Boroughs"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # MEDIAN PRICE BY BOROUGH
    # -----------------------------------------------------

    st.header("Median Price Comparison")

    median_price = (
        df.groupby("neighbourhood_group")["price"]
        .median()
        .reset_index()
    )

    fig = px.bar(
        median_price,
        x="neighbourhood_group",
        y="price",
        color="neighbourhood_group",
        text_auto=True,
        title="Median Airbnb Price by Borough"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # ROOM TYPE COUNTS
    # -----------------------------------------------------

    st.header("Room Type Distribution")

    room_counts = df["room_type"].value_counts().reset_index()

    room_counts.columns = ["room_type", "count"]

    fig = px.pie(
        room_counts,
        names="room_type",
        values="count",
        hole=0.45,
        title="Listing Distribution by Room Type"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # LOCATION SCATTER
    # -----------------------------------------------------

    st.header("🌍 Geographic Listing Distribution")

    map_df = df.sample(
        min(10000, len(df)),
        random_state=42
    )

    fig = px.scatter_map(
        map_df,
        lat="latitude",
        lon="longitude",
        color="neighbourhood_group",
        hover_data=["price", "room_type", "neighbourhood"],
        zoom=9,
        title="Airbnb Listings Across NYC"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =========================================================
# MODEL INSIGHTS
# =========================================================

elif page == "🧠 Model Insights":

    st.title("🧠 Model Insights")

    st.write(
        "Performance evaluation of the Polynomial Regression model "
        "on the held-out test set."
    )

    st.divider()

    st.header("Evaluation Metrics")

    st.write(
        "These are the evaluation results obtained during model testing."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "MAE",
            "$71.12"
        )

    with col2:

        st.metric(
            "MSE",
            "34,490.00"
        )

    with col3:

        st.metric(
            "RMSE",
            "$185.71"
        )

    with col4:

        st.metric(
            "R² Score",
            "0.1385"
        )

    st.divider()

    st.header("Understanding the Metrics")

    st.markdown("""
    **Mean Absolute Error (MAE)**

    The average absolute difference between the actual and predicted prices.
    The model's MAE is approximately $71.12.

    **Mean Squared Error (MSE)**

    Measures the average squared prediction error.
    Larger errors are penalized more heavily.

    **Root Mean Squared Error (RMSE)**

    The square root of MSE. It is expressed in the same price unit
    as the target variable.

    **R² Score**

    Indicates the proportion of variance in the target variable
    explained by the model.

    An R² score of approximately 0.1385 means the model explains
    about 13.85% of the variance in the test-set prices.
    """)

    st.divider()

    st.header("Model Pipeline")

    st.code("""
Input Features
      |
      v
ColumnTransformer
      |
      +--> Numerical Features
      |       |
      |       v
      |   PolynomialFeatures (Degree 2)
      |       |
      |       v
      |   StandardScaler
      |
      +--> Categorical Features
              |
              v
          OneHotEncoder
      |
      v
Linear Regression
      |
      v
Predicted Airbnb Price
    """, language="text")

    st.divider()

    st.warning(
        "The current model has limited explanatory performance. "
        "This is an experimental predictive model and its outputs "
        "should be interpreted cautiously."
    )

# =========================================================
# FOOTER
# =========================================================

st.sidebar.caption("Airbnb NYC Price Prediction | ML Project")
