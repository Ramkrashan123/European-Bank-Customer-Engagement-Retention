import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="European Bank | Customer Retention Dashboard",
    page_icon="🏦",
    layout="wide"
)

DATA_FILE = Path(__file__).parent / "European_Bank.csv"

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "European_Bank.csv was not found in the same folder as app.py."
        )
    data = pd.read_csv(DATA_FILE)

    # Standardize common binary fields
    for col in ["Exited", "HasCrCard", "IsActiveMember"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0).astype(int)

    # Create business-friendly labels used by the dashboard
    if "Exited" in data.columns:
        data["RetentionStatus"] = np.where(
            data["Exited"].eq(1), "Exited", "Retained"
        )

    if "IsActiveMember" in data.columns:
        data["ActivityStatus"] = np.where(
            data["IsActiveMember"].eq(1), "Active", "Inactive"
        )

    # A simple, transparent engagement classification.
    # It is a descriptive segmentation, not a machine-learning prediction.
    if "IsActiveMember" in data.columns and "NumOfProducts" in data.columns:
        conditions = [
            (data["IsActiveMember"].eq(1)) & (data["NumOfProducts"] >= 2),
            (data["IsActiveMember"].eq(1)) & (data["NumOfProducts"].eq(1)),
            (data["IsActiveMember"].eq(0)) & (data["NumOfProducts"] >= 2),
        ]
        choices = [
            "High Engagement",
            "Active - Single Product",
            "Inactive - Multiple Products",
        ]
        data["EngagementProfile"] = np.select(
            conditions, choices, default="Low Engagement"
        )

    return data


try:
    df = load_data()
except Exception as e:
    st.error(str(e))
    st.stop()

# ---------- Sidebar ----------
st.sidebar.title("🏦 European Bank")
st.sidebar.caption("Customer Engagement & Retention Dashboard")

st.sidebar.header("Filters")

filtered = df.copy()

if "Geography" in df.columns:
    geographies = sorted(df["Geography"].dropna().astype(str).unique().tolist())
    selected_geo = st.sidebar.multiselect(
        "Geography", geographies, default=geographies
    )
    filtered = filtered[filtered["Geography"].astype(str).isin(selected_geo)]

if "Gender" in df.columns:
    genders = sorted(df["Gender"].dropna().astype(str).unique().tolist())
    selected_gender = st.sidebar.multiselect(
        "Gender", genders, default=genders
    )
    filtered = filtered[filtered["Gender"].astype(str).isin(selected_gender)]

if "Age" in df.columns:
    min_age = int(df["Age"].min())
    max_age = int(df["Age"].max())
    age_range = st.sidebar.slider(
        "Age range", min_age, max_age, (min_age, max_age)
    )
    filtered = filtered[
        filtered["Age"].between(age_range[0], age_range[1])
    ]

if "ActivityStatus" in df.columns:
    activity_options = ["Active", "Inactive"]
    selected_activity = st.sidebar.multiselect(
        "Activity status", activity_options, default=activity_options
    )
    filtered = filtered[
        filtered["ActivityStatus"].isin(selected_activity)
    ]

if "NumOfProducts" in df.columns:
    products = sorted(df["NumOfProducts"].dropna().unique().tolist())
    selected_products = st.sidebar.multiselect(
        "Number of products", products, default=products
    )
    filtered = filtered[
        filtered["NumOfProducts"].isin(selected_products)
    ]

# ---------- Header ----------
st.title("🏦 European Bank Customer Engagement & Retention Dashboard")
st.write(
    "Interactive analysis of customer engagement, product utilization and "
    "customer retention/churn using the European Bank dataset."
)

st.info(
    "Use the filters on the left to change every KPI and chart on the dashboard."
)

# ---------- KPIs ----------
total_customers = len(filtered)
exited_customers = int(filtered["Exited"].sum()) if "Exited" in filtered.columns else 0
retained_customers = total_customers - exited_customers
exit_rate = (exited_customers / total_customers * 100) if total_customers else 0
active_rate = (
    filtered["IsActiveMember"].mean() * 100
    if "IsActiveMember" in filtered.columns and total_customers
    else 0
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{total_customers:,}")
c2.metric("Retained", f"{retained_customers:,}")
c3.metric("Exited", f"{exited_customers:,}")
c4.metric("Exit Rate", f"{exit_rate:.2f}%")

st.divider()

# ---------- Overview ----------
st.header("1. Customer Overview")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Retention Status")
    if "Exited" in filtered.columns and total_customers:
        status_counts = (
            filtered["RetentionStatus"]
            .value_counts()
            .reindex(["Retained", "Exited"], fill_value=0)
        )
        fig, ax = plt.subplots()
        ax.bar(status_counts.index, status_counts.values)
        ax.set_ylabel("Customers")
        ax.set_title("Retained vs Exited Customers")
        st.pyplot(fig, clear_figure=True)

with col2:
    st.subheader("Geography")
    if "Geography" in filtered.columns and total_customers:
        geo_counts = filtered["Geography"].value_counts()
        fig, ax = plt.subplots()
        ax.bar(geo_counts.index.astype(str), geo_counts.values)
        ax.set_ylabel("Customers")
        ax.set_title("Customers by Geography")
        st.pyplot(fig, clear_figure=True)

# ---------- Engagement ----------
st.header("2. Engagement Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Active vs Inactive")
    if "ActivityStatus" in filtered.columns and total_customers:
        activity_counts = (
            filtered["ActivityStatus"]
            .value_counts()
            .reindex(["Active", "Inactive"], fill_value=0)
        )
        fig, ax = plt.subplots()
        ax.bar(activity_counts.index, activity_counts.values)
        ax.set_ylabel("Customers")
        ax.set_title("Activity Status")
        st.pyplot(fig, clear_figure=True)

with col2:
    st.subheader("Exit Rate by Activity")
    if {"ActivityStatus", "Exited"}.issubset(filtered.columns):
        activity_exit = (
            filtered.groupby("ActivityStatus")["Exited"]
            .mean()
            .mul(100)
            .reindex(["Active", "Inactive"])
            .dropna()
        )
        fig, ax = plt.subplots()
        ax.bar(activity_exit.index, activity_exit.values)
        ax.set_ylabel("Exit Rate (%)")
        ax.set_title("Exit Rate by Activity Status")
        st.pyplot(fig, clear_figure=True)

# ---------- Product utilization ----------
st.header("3. Product Utilization")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Customers by Number of Products")
    if "NumOfProducts" in filtered.columns:
        product_counts = filtered["NumOfProducts"].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.bar(product_counts.index.astype(str), product_counts.values)
        ax.set_xlabel("Number of Products")
        ax.set_ylabel("Customers")
        ax.set_title("Product Utilization")
        st.pyplot(fig, clear_figure=True)

with col2:
    st.subheader("Exit Rate by Number of Products")
    if {"NumOfProducts", "Exited"}.issubset(filtered.columns):
        product_exit = (
            filtered.groupby("NumOfProducts")["Exited"]
            .mean()
            .mul(100)
            .sort_index()
        )
        fig, ax = plt.subplots()
        ax.bar(product_exit.index.astype(str), product_exit.values)
        ax.set_xlabel("Number of Products")
        ax.set_ylabel("Exit Rate (%)")
        ax.set_title("Exit Rate by Product Count")
        st.pyplot(fig, clear_figure=True)

# ---------- Engagement profile ----------
st.header("4. Engagement Profile")

if "EngagementProfile" in filtered.columns:
    profile_table = (
        filtered.groupby("EngagementProfile")
        .agg(
            Customers=("CustomerId", "count"),
            Exit_Rate=("Exited", "mean"),
            Average_Balance=("Balance", "mean"),
            Average_Age=("Age", "mean"),
        )
        .reset_index()
    )
    profile_table["Exit_Rate"] = profile_table["Exit_Rate"] * 100
    profile_table["Average_Balance"] = profile_table["Average_Balance"].round(2)
    profile_table["Average_Age"] = profile_table["Average_Age"].round(1)

    st.dataframe(
        profile_table.style.format({
            "Exit_Rate": "{:.2f}%",
            "Average_Balance": "{:,.2f}",
            "Average_Age": "{:.1f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ---------- Financial / customer profile ----------
st.header("5. Customer & Financial Profile")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Age Distribution")
    if "Age" in filtered.columns and total_customers:
        fig, ax = plt.subplots()
        ax.hist(filtered["Age"].dropna(), bins=15)
        ax.set_xlabel("Age")
        ax.set_ylabel("Customers")
        ax.set_title("Age Distribution")
        st.pyplot(fig, clear_figure=True)

with col2:
    st.subheader("Balance Distribution")
    if "Balance" in filtered.columns and total_customers:
        fig, ax = plt.subplots()
        ax.hist(filtered["Balance"].dropna(), bins=20)
        ax.set_xlabel("Balance")
        ax.set_ylabel("Customers")
        ax.set_title("Balance Distribution")
        st.pyplot(fig, clear_figure=True)

# ---------- Retention table ----------
st.header("6. Retention Analysis")

if {"Geography", "Exited"}.issubset(filtered.columns):
    geo_retention = (
        filtered.groupby("Geography")
        .agg(
            Customers=("CustomerId", "count"),
            Exited=("Exited", "sum"),
            Exit_Rate=("Exited", "mean"),
        )
        .reset_index()
    )
    geo_retention["Retained"] = geo_retention["Customers"] - geo_retention["Exited"]
    geo_retention["Exit_Rate"] *= 100

    st.subheader("Retention by Geography")
    st.dataframe(
        geo_retention[
            ["Geography", "Customers", "Retained", "Exited", "Exit_Rate"]
        ].style.format({"Exit_Rate": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )

# ---------- Customer data ----------
st.header("7. Customer Data")

show_cols = [
    c for c in [
        "Year", "CustomerId", "Surname", "CreditScore", "Geography",
        "Gender", "Age", "Tenure", "Balance", "NumOfProducts",
        "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited",
        "RetentionStatus", "ActivityStatus", "EngagementProfile"
    ] if c in filtered.columns
]

st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)

csv_download = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download filtered customer data",
    data=csv_download,
    file_name="European_Bank_Filtered_Data.csv",
    mime="text/csv",
)

# ---------- Recommendations ----------
st.header("8. Retention Recommendations")

recommendations = [
    "Prioritize inactive customers for proactive engagement and service review.",
    "Use engagement profiles to create differentiated customer journeys.",
    "Review low product-utilization customers for relevant cross-sell opportunities.",
    "Monitor exit rate by geography, activity and product count.",
    "Use the dashboard regularly to identify changes in retention KPIs.",
    "Treat demographic variables as contextual segmentation variables, not automatic causal explanations."
]

for item in recommendations:
    st.markdown(f"- {item}")

st.caption(
    "European Bank Customer Engagement & Retention Analytics | "
    "Python + Pandas + Streamlit"
)
