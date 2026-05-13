import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("AI-Based Buyer Segmentation & Real Estate Intelligence Dashboard")

# ---------------------------------------------------
# FILE UPLOADS
# ---------------------------------------------------

client_file = st.file_uploader(
    "Upload Client CSV File",
    type=["csv"],
    key="client"
)

property_file = st.file_uploader(
    "Upload Property CSV File",
    type=["csv"],
    key="property"
)

# ---------------------------------------------------
# CLIENT DATA PROCESSING
# ---------------------------------------------------

if client_file is not None:

    # READ CLIENT CSV
    df = pd.read_csv(client_file)

    st.subheader("Client Dataset")

    st.write(df.head())

    # ---------------------------------------------------
    # DATA CLEANING
    # ---------------------------------------------------

    # Convert DOB to Age
    if 'date_of_birth' in df.columns:

        df['date_of_birth'] = pd.to_datetime(
            df['date_of_birth'],
            errors='coerce'
        )

        current_year = pd.Timestamp.now().year

        df['Age'] = (
            current_year -
            df['date_of_birth'].dt.year
        )

    # Fill missing values
    df = df.ffill()

    # Remove duplicates
    df = df.drop_duplicates()

    # ---------------------------------------------------
    # FEATURE ENCODING
    # ---------------------------------------------------

    label_encoder = LabelEncoder()

    categorical_columns = [
        'client_type',
        'region',
        'acquisition_purpose',
        'referral_channel',
        'country'
    ]

    for col in categorical_columns:

        if col in df.columns:

            df[col] = label_encoder.fit_transform(
                df[col].astype(str)
            )

    # ---------------------------------------------------
    # FEATURE SELECTION
    # ---------------------------------------------------

    features = []

    if 'Age' in df.columns:
        features.append('Age')

    if 'satisfaction_score' in df.columns:
        features.append('satisfaction_score')

    # Check valid features
    if len(features) < 1:

        st.error("No valid numeric columns found.")

        st.stop()

    numeric_df = df[features]

    # ---------------------------------------------------
    # FEATURE SCALING
    # ---------------------------------------------------

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        numeric_df
    )

    # ---------------------------------------------------
    # KMEANS CLUSTERING
    # ---------------------------------------------------

    kmeans = KMeans(
        n_clusters=4,
        random_state=42
    )

    df["Cluster"] = kmeans.fit_predict(
        scaled_data
    )

    # ---------------------------------------------------
    # SILHOUETTE SCORE
    # ---------------------------------------------------

    score = silhouette_score(
        scaled_data,
        df["Cluster"]
    )

    st.subheader("Silhouette Score")

    st.write(round(score, 3))

    # ---------------------------------------------------
    # KMEANS CENTERS
    # ---------------------------------------------------

    st.subheader("KMeans Cluster Centers")

    st.write(kmeans.cluster_centers_)

    # ---------------------------------------------------
    # SIDEBAR FILTERS
    # ---------------------------------------------------

    st.sidebar.header("Filter Buyers")

    # Country Filter
    if 'country' in df.columns:

        selected_country = st.sidebar.selectbox(
            "Select Country",
            ["All"] + list(df['country'].unique())
        )

        if selected_country != "All":

            df = df[
                df['country'] == selected_country
            ]

    # Region Filter
    if 'region' in df.columns:

        selected_region = st.sidebar.selectbox(
            "Select Region",
            ["All"] + list(df['region'].unique())
        )

        if selected_region != "All":

            df = df[
                df['region'] == selected_region
            ]

    # Client Type Filter
    if 'client_type' in df.columns:

        selected_type = st.sidebar.selectbox(
            "Select Client Type",
            ["All"] + list(df['client_type'].unique())
        )

        if selected_type != "All":

            df = df[
                df['client_type'] == selected_type
            ]

    # ---------------------------------------------------
    # CLUSTERED DATA
    # ---------------------------------------------------

    st.subheader("Clustered Client Data")

    st.write(df.head())

    # ---------------------------------------------------
    # CLUSTER DISTRIBUTION
    # ---------------------------------------------------

    st.subheader("Cluster Distribution")

    st.bar_chart(
        df['Cluster'].value_counts()
    )

    # Pie Chart
    st.subheader("Cluster Percentage")

    fig1, ax1 = plt.subplots()

    df['Cluster'].value_counts().plot.pie(
        autopct='%1.1f%%',
        ax=ax1
    )

    st.pyplot(fig1)

    # ---------------------------------------------------
    # INVESTOR BEHAVIOR DASHBOARD
    # ---------------------------------------------------

    st.subheader("Investor Behavior Dashboard")

    if 'Age' in df.columns:

        fig2, ax2 = plt.subplots()

        ax2.hist(
            df['Age'],
            bins=10
        )

        ax2.set_xlabel("Age")

        ax2.set_ylabel("Count")

        st.pyplot(fig2)

    # ---------------------------------------------------
    # GEOGRAPHIC BUYER ANALYSIS
    # ---------------------------------------------------

    st.subheader("Geographic Buyer Analysis")

    if 'region' in df.columns:

        region_counts = df.groupby(
            'region'
        )['Cluster'].count()

        st.bar_chart(region_counts)

    # ---------------------------------------------------
    # SEGMENT INSIGHTS
    # ---------------------------------------------------

    st.subheader("Segment Insights")

    cluster_counts = df['Cluster'].value_counts()

    st.write(
        "Total Buyers:",
        len(df)
    )

    st.write(
        "Largest Cluster:",
        cluster_counts.idxmax()
    )

    st.write(
        "Buyers in Largest Cluster:",
        cluster_counts.max()
    )

    if 'Age' in df.columns:

        st.write(
            "Average Buyer Age:",
            round(df['Age'].mean(), 2)
        )

    # ---------------------------------------------------
    # DOWNLOAD BUTTON
    # ---------------------------------------------------

    csv = df.to_csv(index=False).encode(
        'utf-8'
    )

    st.download_button(
        label="Download Clustered Client Data",
        data=csv,
        file_name='clustered_client_data.csv',
        mime='text/csv'
    )

# ---------------------------------------------------
# PROPERTY DATA PROCESSING
# ---------------------------------------------------

if property_file is not None:

    property_df = pd.read_csv(property_file)

    st.subheader("Property Dataset")

    st.write(property_df.head())

    # ---------------------------------------------------
    # CLEAN PROPERTY DATA
    # ---------------------------------------------------

    if 'sale_price' in property_df.columns:

        property_df['sale_price'] = (
            property_df['sale_price']
            .replace('[\$,]', '', regex=True)
            .astype(float)
        )

    # ---------------------------------------------------
    # PROPERTY INSIGHTS
    # ---------------------------------------------------

    st.subheader("Property Insights")

    st.write(
        "Total Properties:",
        len(property_df)
    )

    if 'sale_price' in property_df.columns:

        st.write(
            "Average Property Price:",
            round(
                property_df['sale_price'].mean(),
                2
            )
        )

    # ---------------------------------------------------
    # UNIT CATEGORY DISTRIBUTION
    # ---------------------------------------------------

    if 'unit_category' in property_df.columns:

        st.subheader("Unit Category Distribution")

        st.bar_chart(
            property_df['unit_category']
            .value_counts()
        )

    # ---------------------------------------------------
    # TOWER ANALYSIS
    # ---------------------------------------------------

    if 'tower_number' in property_df.columns:

        st.subheader("Tower-wise Sales")

        st.bar_chart(
            property_df['tower_number']
            .value_counts()
        )

    # ---------------------------------------------------
    # PROPERTY PRICE DISTRIBUTION
    # ---------------------------------------------------

    if 'sale_price' in property_df.columns:

        st.subheader("Property Price Distribution")

        fig3, ax3 = plt.subplots()

        ax3.hist(
            property_df['sale_price'],
            bins=10
        )

        ax3.set_xlabel("Sale Price")

        ax3.set_ylabel("Count")

        st.pyplot(fig3)

    # ---------------------------------------------------
    # LISTING STATUS
    # ---------------------------------------------------

    if 'listing_status' in property_df.columns:

        st.subheader("Listing Status")

        st.bar_chart(
            property_df['listing_status']
            .value_counts()
        )

    # ---------------------------------------------------
    # DOWNLOAD PROPERTY DATA
    # ---------------------------------------------------

    property_csv = property_df.to_csv(
        index=False
    ).encode('utf-8')

    st.download_button(
        label="Download Property Data",
        data=property_csv,
        file_name='property_data.csv',
        mime='text/csv'
    )

# ---------------------------------------------------
# NO FILE MESSAGE
# ---------------------------------------------------

if client_file is None and property_file is None:

    st.info(
        "Please upload Client CSV and Property CSV files."
    )