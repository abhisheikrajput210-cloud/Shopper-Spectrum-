"""
SHOPPER SPECTRUM
Customer Segmentation & Product Recommendation System
Streamlit Interactive Dashboard + Full EDA
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #5a6a7a;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        border-radius: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Paths — resolve relative to this app.py (project root)
# -----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent

# Prefer project-local paths (works on Windows / your machine)
_candidates = [
    BASE,  # app.py sits next to data/
    BASE.parent,  # app.py inside artifacts/ or src/
    Path.cwd(),  # current working directory
]

DATA_CLEAN = None
DATA_RAW = None
RFM_PATH = None
MODELS = None
POPULAR_PATH = None

for root in _candidates:
    clean = root / "data" / "processed" / "cleaned_retail.csv"
    if clean.exists():
        DATA_CLEAN = clean
        DATA_RAW = root / "data" / "raw" / "online_retail.csv"
        RFM_PATH = root / "data" / "processed" / "rfm.csv"
        MODELS = root / "outputs" / "models"
        POPULAR_PATH = root / "data" / "processed" / "popular_products.csv"
        break

if DATA_CLEAN is None:
    # Last-resort absolute fallback (sandbox only)
    DATA_CLEAN = Path("/home/workdir/data/processed/cleaned_retail.csv")
    DATA_RAW = Path("/home/workdir/data/raw/online_retail.csv")
    RFM_PATH = Path("/home/workdir/data/processed/rfm.csv")
    MODELS = Path("/home/workdir/outputs/models")
    POPULAR_PATH = Path("/home/workdir/data/processed/popular_products.csv")


# -----------------------------------------------------------------------------
# Data loading (cached)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned retail data...")
def load_cleaned_data():
    if not Path(DATA_CLEAN).exists():
        raise FileNotFoundError(
            f"Cleaned data not found at: {DATA_CLEAN}\n"
            "Expected layout: <project>/data/processed/cleaned_retail.csv\n"
            "Place cleaned_retail.csv there, or run the EDA notebook first."
        )
    df = pd.read_csv(DATA_CLEAN)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    if "TotalPrice" not in df.columns:
        df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["Day"] = df["InvoiceDate"].dt.day_name()
    df["Month"] = df["InvoiceDate"].dt.month_name()
    return df


@st.cache_data(show_spinner="Building / loading RFM features...")
def load_rfm(_df):
    """Load RFM / segments CSV if present; otherwise compute from cleaned data."""
    candidates = [
        BASE / "outputs" / "customer_segments.csv",
        BASE / "data" / "processed" / "rfm.csv",
    ]
    if RFM_PATH is not None:
        candidates.append(Path(RFM_PATH))

    for candidate in candidates:
        if candidate.exists():
            rfm = pd.read_csv(candidate)
            # Normalise common column name variants
            colmap = {c: c for c in rfm.columns}
            for c in rfm.columns:
                key = c.lower().replace(" ", "").replace("_", "")
                if key in ("segment", "clusterlabel", "label") and "Segment" not in rfm.columns:
                    colmap[c] = "Segment"
                if key == "cluster" and c != "Cluster":
                    colmap[c] = "Cluster"
            rfm = rfm.rename(columns=colmap)
            if "Segment" in rfm.columns or "Cluster" in rfm.columns:
                if "Segment" not in rfm.columns:
                    rfm["Segment"] = "Cluster " + rfm["Cluster"].astype(str)
                return rfm

    # Compute RFM on the fly
    reference_date = _df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        _df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    rfm_log = rfm[["Recency", "Frequency", "Monetary"]].apply(np.log1p)
    scaler_tmp = StandardScaler()
    scaled = scaler_tmp.fit_transform(rfm_log)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = km.fit_predict(scaled)

    profiles = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    sorted_by_mon = profiles["Monetary"].sort_values(ascending=False).index.tolist()
    sorted_by_rec = profiles["Recency"].sort_values(ascending=False).index.tolist()
    label_map = {}
    label_map[sorted_by_mon[0]] = "High-Value Loyal Customers"
    remaining = [c for c in sorted_by_rec if c not in label_map]
    label_map[remaining[0]] = "At-Risk / Inactive Customers"
    remaining = [c for c in profiles.index if c not in label_map]
    remaining_sorted = sorted(remaining, key=lambda c: profiles.loc[c, "Recency"])
    label_map[remaining_sorted[0]] = "Recent Low-Spending Customers"
    last = [c for c in profiles.index if c not in label_map][0]
    label_map[last] = "Regular / Potential Loyal Customers"
    rfm["Segment"] = rfm["Cluster"].map(label_map)
    return rfm


@st.cache_resource
def load_models():
    """
    Load models using your project file names under outputs/models/:
      kmeans_model.pkl
      rfm_scaler.pkl          (or scaler.pkl)
      recommendation_model.pkl
      product_customer_matrix.pkl
      product_descriptions.pkl
    """
    kmeans_path = MODELS / "kmeans_model.pkl"
    scaler_path = MODELS / "rfm_scaler.pkl"
    if not scaler_path.exists():
        scaler_path = MODELS / "scaler.pkl"
    nn_path = MODELS / "recommendation_model.pkl"
    desc_path = MODELS / "product_descriptions.pkl"
    matrix_path = MODELS / "product_customer_matrix.pkl"

    missing = [
        p for p in (kmeans_path, scaler_path, nn_path, desc_path, matrix_path) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n  " + "\n  ".join(str(m) for m in missing)
        )

    kmeans = joblib.load(kmeans_path)
    scaler = joblib.load(scaler_path)
    nn = joblib.load(nn_path)
    descriptions = joblib.load(desc_path)
    pcm = joblib.load(matrix_path)

    # product_customer_matrix may be a DataFrame (index = StockCode) or ndarray
    if isinstance(pcm, pd.DataFrame):
        product_codes = [str(c) for c in pcm.index.tolist()]
        product_matrix = pcm.values
    else:
        codes_path = MODELS / "product_codes.pkl"
        if codes_path.exists():
            product_codes = [str(c) for c in joblib.load(codes_path)]
        else:
            product_codes = [str(i) for i in range(len(pcm))]
        product_matrix = np.asarray(pcm)

    if isinstance(descriptions, dict):
        descriptions = {str(k): v for k, v in descriptions.items()}
    elif isinstance(descriptions, pd.Series):
        descriptions = {str(k): v for k, v in descriptions.items()}

    return kmeans, scaler, nn, product_codes, product_matrix, descriptions


@st.cache_data
def load_popular(_df):
    if POPULAR_PATH is not None and Path(POPULAR_PATH).exists():
        return pd.read_csv(POPULAR_PATH)
    # Derive from data
    return (
        _df.groupby(["StockCode", "Description"])["Quantity"]
        .sum()
        .reset_index()
        .sort_values("Quantity", ascending=False)
        .head(50)
    )


# -----------------------------------------------------------------------------
# Helper: segment colors
# -----------------------------------------------------------------------------
SEGMENT_COLORS = {
    "High-Value Loyal Customers": "#2ecc71",
    "Regular / Potential Loyal Customers": "#3498db",
    "Recent Low-Spending Customers": "#f39c12",
    "At-Risk / Inactive Customers": "#e74c3c",
}


def recommend_products(stock_code, nn, product_codes, product_matrix, descriptions, top_n=5):
    stock_code = str(stock_code)
    codes = [str(c) for c in product_codes]
    if stock_code not in codes:
        return pd.DataFrame({"StockCode": [], "Description": [], "Similarity": []})
    idx = codes.index(stock_code)
    distances, indices = nn.kneighbors(
        product_matrix[idx].reshape(1, -1), n_neighbors=top_n + 1
    )
    results = []
    for dist, i in zip(distances[0][1:], indices[0][1:]):
        code = codes[i]
        results.append(
            {
                "StockCode": code,
                "Description": descriptions.get(code, descriptions.get(product_codes[i], "Unknown")),
                "Similarity": round(1 - float(dist), 4),
            }
        )
    return pd.DataFrame(results)


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
st.sidebar.title("🛒 Shopper Spectrum")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Overview Dashboard",
        "📊 Exploratory Data Analysis",
        "👥 Customer Segmentation",
        "🎁 Product Recommendations",
        "📈 Interactive Insights",
    ],
)
st.sidebar.markdown("---")
st.sidebar.info(
    "This app presents a full EDA of the Online Retail dataset, "
    "RFM-based K-Means customer segmentation (K=4), and "
    "item-based collaborative filtering recommendations."
)

# Load data
df = load_cleaned_data()
rfm = load_rfm(df)
try:
    kmeans, scaler, nn_model, product_codes, product_matrix, descriptions = load_models()
    models_ok = True
except Exception as e:
    st.sidebar.warning(f"Models not fully loaded (recommendations / live predict may be limited):\n{e}")
    models_ok = False
    kmeans = scaler = nn_model = product_codes = product_matrix = descriptions = None

# -----------------------------------------------------------------------------
# PAGE 1: Overview Dashboard
# -----------------------------------------------------------------------------
if page == "🏠 Overview Dashboard":
    st.markdown('<p class="main-header">Shopper Spectrum</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Customer Segmentation & Product Recommendation System</p>',
        unsafe_allow_html=True,
    )

    # KPI metrics
    total_revenue = df["TotalPrice"].sum()
    total_orders = df["InvoiceNo"].nunique()
    total_customers = df["CustomerID"].nunique()
    total_products = df["StockCode"].nunique()
    avg_order_value = total_revenue / total_orders if total_orders else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Revenue", f"£{total_revenue:,.0f}")
    c2.metric("Unique Orders", f"{total_orders:,}")
    c3.metric("Customers", f"{total_customers:,}")
    c4.metric("Products", f"{total_products:,}")
    c5.metric("Avg Order Value", f"£{avg_order_value:,.2f}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Monthly Revenue Trend")
        monthly = df.groupby("YearMonth")["TotalPrice"].sum().reset_index()
        fig = px.line(
            monthly,
            x="YearMonth",
            y="TotalPrice",
            markers=True,
            labels={"TotalPrice": "Revenue (£)", "YearMonth": "Month"},
        )
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Revenue by Country (Top 10)")
        country_rev = (
            df.groupby("Country")["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        fig = px.bar(
            country_rev,
            x="TotalPrice",
            y="Country",
            orientation="h",
            labels={"TotalPrice": "Revenue (£)"},
            color="TotalPrice",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=350, yaxis={"categoryorder": "total ascending"}, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Customer Segments Distribution")
        seg_counts = rfm["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig = px.pie(
            seg_counts,
            names="Segment",
            values="Count",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            hole=0.4,
        )
        fig.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col_d:
        st.subheader("Top 10 Products by Quantity")
        top_prod = (
            df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        fig = px.bar(
            top_prod,
            x="Quantity",
            y="Description",
            orientation="h",
            color="Quantity",
            color_continuous_scale="Teal",
        )
        fig.update_layout(height=380, yaxis={"categoryorder": "total ascending"}, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Quick Dataset Snapshot")
    st.dataframe(df.head(10), use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 2: Full EDA
# -----------------------------------------------------------------------------
elif page == "📊 Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    st.markdown(
        "Comprehensive analysis covering data quality, sales trends, products, "
        "geography, customer behaviour, and time-based patterns."
    )

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "Data Quality",
            "Sales Trends",
            "Products",
            "Geography",
            "Customers & RFM",
            "Time Patterns",
            "Pareto & Relationships",
        ]
    )

    # ----- Tab 1: Data Quality -----
    with tab1:
        st.subheader("1. Data Quality Overview")
        st.markdown(
            """
            The original Online Retail dataset contains transaction-level records.
            Cleaning steps applied:
            - Removed rows with missing `CustomerID`
            - Removed cancelled invoices (InvoiceNo starting with 'C')
            - Removed non-positive Quantity or UnitPrice
            - Dropped exact duplicate rows
            - Filled missing descriptions via StockCode mapping
            """
        )

        c1, c2, c3 = st.columns(3)
        # Approximate original stats from notebook
        c1.metric("Original Records", "541,909")
        c2.metric("Cleaned Records", f"{len(df):,}")
        c3.metric("Records Removed", f"{541909 - len(df):,}")

        st.markdown("**Cleaned dataset info**")
        info_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Non-Null": df.notnull().sum().values,
                "Null %": (df.isnull().mean() * 100).round(2).values,
                "Dtype": df.dtypes.astype(str).values,
            }
        )
        st.dataframe(info_df, use_container_width=True)

        st.markdown("**Statistical Summary (numeric)**")
        st.dataframe(df[["Quantity", "UnitPrice", "TotalPrice"]].describe().T, use_container_width=True)

        st.markdown("**Missing values in cleaned data**")
        miss = df.isnull().sum()
        st.write(miss[miss > 0] if miss.sum() > 0 else "No missing values remaining.")

    # ----- Tab 2: Sales Trends -----
    with tab2:
        st.subheader("2. Sales Performance")

        monthly_rev = df.groupby("YearMonth")["TotalPrice"].sum().reset_index()
        monthly_orders = df.groupby("YearMonth")["InvoiceNo"].nunique().reset_index()
        monthly_orders.columns = ["YearMonth", "Orders"]

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(x=monthly_rev["YearMonth"], y=monthly_rev["TotalPrice"], name="Revenue", mode="lines+markers"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(x=monthly_orders["YearMonth"], y=monthly_orders["Orders"], name="Orders", opacity=0.5),
            secondary_y=True,
        )
        fig.update_layout(title="Monthly Revenue & Order Volume", height=420)
        fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
        fig.update_yaxes(title_text="Number of Orders", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

        # Average order value
        aov = (
            df.groupby("InvoiceNo")["TotalPrice"]
            .sum()
            .reset_index()
        )
        aov.columns = ["InvoiceNo", "OrderValue"]
        st.subheader("Average Order Value Distribution")
        fig = px.histogram(aov, x="OrderValue", nbins=50, labels={"OrderValue": "Order Value (£)"})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Median order value: £{aov['OrderValue'].median():.2f} | Mean: £{aov['OrderValue'].mean():.2f}")

    # ----- Tab 3: Products -----
    with tab3:
        st.subheader("3. Product Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Top 15 Products by Revenue**")
            top_rev = (
                df.groupby("Description")["TotalPrice"]
                .sum()
                .sort_values(ascending=False)
                .head(15)
                .reset_index()
            )
            fig = px.bar(top_rev, x="TotalPrice", y="Description", orientation="h", color="TotalPrice", color_continuous_scale="Viridis")
            fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"}, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("**Top 15 Products by Quantity Sold**")
            top_qty = (
                df.groupby("Description")["Quantity"]
                .sum()
                .sort_values(ascending=False)
                .head(15)
                .reset_index()
            )
            fig = px.bar(top_qty, x="Quantity", y="Description", orientation="h", color="Quantity", color_continuous_scale="Plasma")
            fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"}, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Quantity vs Unit Price (sample of 5,000 points)**")
        sample = df.sample(min(5000, len(df)), random_state=42)
        fig = px.scatter(
            sample,
            x="UnitPrice",
            y="Quantity",
            opacity=0.4,
            labels={"UnitPrice": "Unit Price (£)", "Quantity": "Quantity"},
            title="Relationship between Quantity and Unit Price",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # ----- Tab 4: Geography -----
    with tab4:
        st.subheader("4. Geographical Analysis")
        country_stats = (
            df.groupby("Country")
            .agg(
                Revenue=("TotalPrice", "sum"),
                Orders=("InvoiceNo", "nunique"),
                Customers=("CustomerID", "nunique"),
            )
            .reset_index()
            .sort_values("Revenue", ascending=False)
        )

        st.dataframe(
            country_stats.style.format({"Revenue": "£{:,.2f}"}),
            use_container_width=True,
            height=400,
        )

        fig = px.bar(
            country_stats.head(12),
            x="Country",
            y="Revenue",
            color="Orders",
            title="Top Countries by Revenue (colour = order count)",
            labels={"Revenue": "Revenue (£)"},
        )
        fig.update_layout(height=420, xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

        uk_share = country_stats.loc[country_stats["Country"] == "United Kingdom", "Revenue"].sum() / country_stats["Revenue"].sum() * 100
        st.info(f"United Kingdom accounts for approximately **{uk_share:.1f}%** of total revenue.")

    # ----- Tab 5: Customers & RFM -----
    with tab5:
        st.subheader("5. Customer Behaviour & RFM Distributions")

        st.markdown(
            """
            **RFM Features**
            - **Recency**: Days since last purchase (lower = more recent)
            - **Frequency**: Number of unique invoices
            - **Monetary**: Total spend (£)
            """
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Recency (days)", f"{rfm['Recency'].mean():.1f}")
        c2.metric("Avg Frequency", f"{rfm['Frequency'].mean():.2f}")
        c3.metric("Avg Monetary (£)", f"{rfm['Monetary'].mean():,.2f}")

        fig = make_subplots(rows=1, cols=3, subplot_titles=["Recency", "Frequency", "Monetary"])
        fig.add_trace(go.Histogram(x=rfm["Recency"], nbinsx=40, name="Recency"), row=1, col=1)
        fig.add_trace(go.Histogram(x=rfm["Frequency"], nbinsx=40, name="Frequency"), row=1, col=2)
        fig.add_trace(go.Histogram(x=rfm["Monetary"], nbinsx=40, name="Monetary"), row=1, col=3)
        fig.update_layout(height=350, showlegend=False, title_text="RFM Feature Distributions")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Purchase Frequency Distribution**")
        freq = df.groupby("CustomerID")["InvoiceNo"].nunique().reset_index()
        freq.columns = ["CustomerID", "PurchaseFrequency"]
        fig = px.histogram(freq, x="PurchaseFrequency", nbins=30, labels={"PurchaseFrequency": "Unique Orders"})
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**RFM Summary Statistics**")
        st.dataframe(rfm[["Recency", "Frequency", "Monetary"]].describe().T, use_container_width=True)

    # ----- Tab 6: Time Patterns -----
    with tab6:
        st.subheader("6. Time-Based Analysis")

        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_rev = df.groupby("Day")["TotalPrice"].sum().reindex(day_order).reset_index()
        day_rev.columns = ["Day", "Revenue"]

        hour_rev = df.groupby("Hour")["TotalPrice"].sum().reset_index()

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(day_rev, x="Day", y="Revenue", title="Revenue by Day of Week", color="Revenue", color_continuous_scale="Blues")
            fig.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(hour_rev, x="Hour", y="TotalPrice", title="Revenue by Hour of Day", labels={"TotalPrice": "Revenue (£)"}, color="TotalPrice", color_continuous_scale="Oranges")
            fig.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        monthly_ord = df.groupby("YearMonth")["InvoiceNo"].nunique().reset_index()
        monthly_ord.columns = ["YearMonth", "Orders"]
        fig = px.line(monthly_ord, x="YearMonth", y="Orders", markers=True, title="Monthly Order Volume")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ----- Tab 7: Pareto & Relationships -----
    with tab7:
        st.subheader("7. Customer Revenue Contribution (Pareto) & RFM Relationships")

        cust_rev = (
            df.groupby("CustomerID")["TotalPrice"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        cust_rev.columns = ["CustomerID", "Revenue"]
        cust_rev["CumRev%"] = cust_rev["Revenue"].cumsum() / cust_rev["Revenue"].sum() * 100
        cust_rev["CumCust%"] = np.arange(1, len(cust_rev) + 1) / len(cust_rev) * 100

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cust_rev["CumCust%"], y=cust_rev["CumRev%"], mode="lines", name="Cumulative Revenue"))
        fig.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="80%")
        fig.add_vline(x=20, line_dash="dash", line_color="green", annotation_text="20%")
        fig.update_layout(
            title="Pareto Chart – Customer Revenue Contribution",
            xaxis_title="Cumulative % of Customers",
            yaxis_title="Cumulative % of Revenue",
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

        top20 = int(np.ceil(len(cust_rev) * 0.20))
        share = cust_rev.head(top20)["Revenue"].sum() / cust_rev["Revenue"].sum() * 100
        st.success(f"Top 20% of customers contribute **{share:.2f}%** of total revenue (classic Pareto / 80-20 pattern).")

        st.markdown("**Top 10 Customers by Revenue**")
        st.dataframe(cust_rev.head(10).style.format({"Revenue": "£{:,.2f}", "CumRev%": "{:.2f}%", "CumCust%": "{:.3f}%"}), use_container_width=True)

        st.markdown("**RFM Feature Correlations**")
        corr = rfm[["Recency", "Frequency", "Monetary"]].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="RFM Correlation Heatmap")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 3: Customer Segmentation
# -----------------------------------------------------------------------------
elif page == "👥 Customer Segmentation":
    st.header("RFM-Based Customer Segmentation (K-Means, K=4)")
    st.markdown(
        """
        Customers are grouped using **Recency**, **Frequency**, and **Monetary** features.
        Features were log-transformed and standardised before clustering.
        **K=4** was selected for better business interpretability.
        """
    )

    # Segment profiles
    profile = (
        rfm.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
        )
        .reset_index()
    )
    profile["Share %"] = (profile["Customers"] / profile["Customers"].sum() * 100).round(1)

    st.subheader("Segment Profiles")
    st.dataframe(
        profile.style.format(
            {
                "Avg_Recency": "{:.1f}",
                "Avg_Frequency": "{:.2f}",
                "Avg_Monetary": "£{:,.2f}",
                "Total_Revenue": "£{:,.0f}",
            }
        ),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            profile,
            x="Segment",
            y="Customers",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Number of Customers per Segment",
        )
        fig.update_layout(height=400, showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            profile,
            x="Segment",
            y="Avg_Monetary",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            title="Average Monetary Value by Segment",
            labels={"Avg_Monetary": "Avg Monetary (£)"},
        )
        fig.update_layout(height=400, showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("3D RFM Scatter by Segment")
    sample_rfm = rfm.sample(min(2000, len(rfm)), random_state=42)
    fig = px.scatter_3d(
        sample_rfm,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        opacity=0.7,
        title="Customer Positions in RFM Space (sample)",
    )
    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Descriptions & Strategies")
    st.markdown(
        """
        | Segment | Characteristics | Suggested Strategy |
        |---------|-----------------|--------------------|
        | **High-Value Loyal** | Very recent purchases, high frequency, highest spend | VIP treatment, exclusive offers, loyalty rewards |
        | **Regular / Potential Loyal** | Moderate recency, frequency & spend | Nurture with personalised campaigns to increase frequency |
        | **Recent Low-Spending** | Bought recently but low volume/spend | Cross-sell / upsell, product discovery incentives |
        | **At-Risk / Inactive** | Long time since last purchase, low activity | Win-back campaigns, reactivation discounts |
        """
    )

    st.subheader("Predict Segment for a New Customer")
    with st.form("predict_segment"):
        r_in = st.number_input("Recency (days since last purchase)", min_value=1, max_value=400, value=30)
        f_in = st.number_input("Frequency (number of orders)", min_value=1, max_value=300, value=3)
        m_in = st.number_input("Monetary (total spend £)", min_value=1.0, max_value=300000.0, value=500.0)
        submitted = st.form_submit_button("Predict Segment")
        if submitted and models_ok:
            log_feats = np.log1p([[r_in, f_in, m_in]])
            scaled = scaler.transform(log_feats)
            pred = kmeans.predict(scaled)[0]
            # Map cluster id to segment name using majority from rfm
            seg_name = rfm.loc[rfm["Cluster"] == pred, "Segment"].mode().iloc[0]
            st.success(f"**Predicted Segment:** {seg_name}")
            st.write(f"Cluster ID: {pred}")

# -----------------------------------------------------------------------------
# PAGE 4: Product Recommendations
# -----------------------------------------------------------------------------
elif page == "🎁 Product Recommendations":
    st.header("Item-Based Collaborative Filtering")
    st.markdown(
        """
        Recommendations are generated by finding products that are frequently purchased
        **together by the same customers** (co-purchase / item-based similarity).
        """
    )

    popular = load_popular(df)
    if not popular.empty:
        st.subheader("Popular Products (quick pick)")
        st.dataframe(popular.head(15), use_container_width=True)
        st.caption(
            "Note: very high quantities (e.g. 80,995 for PAPER CRAFT) come from "
            "a few large wholesale-style orders in the original Online Retail dataset — this is expected."
        )

    # Build product catalogue from cleaned data (always available)
    product_catalog = (
        df.dropna(subset=["Description"])
        .groupby("StockCode", as_index=False)
        .agg(
            Description=("Description", lambda x: x.mode().iloc[0]),
            Qty=("Quantity", "sum"),
        )
        .sort_values("Qty", ascending=False)
    )
    product_catalog["StockCode"] = product_catalog["StockCode"].astype(str)
    product_catalog["label"] = (
        product_catalog["StockCode"] + " — " + product_catalog["Description"].str[:55]
    )

    # Prefer popular products at the top of the dropdown
    default_labels = product_catalog.head(200)["label"].tolist()

    selected_label = st.selectbox(
        "Select a product (type to search by code or name)",
        options=default_labels,
        index=0,
        help="List shows the 200 most purchased products. Type to filter.",
    )
    top_n = st.slider("Number of recommendations", 3, 10, 5)

    stock_code = selected_label.split(" — ")[0].strip()
    selected_desc_series = product_catalog.loc[
        product_catalog["StockCode"] == stock_code, "Description"
    ]
    selected_desc = selected_desc_series.iloc[0] if len(selected_desc_series) else ""
    st.write(f"**Selected:** `{stock_code}` — {selected_desc}")

    # ---- Recommendation logic ----
    recs = pd.DataFrame()

    # Path A: use trained NearestNeighbors model if available
    if models_ok and product_codes is not None:
        codes_str = [str(c) for c in product_codes]
        desc_str = {str(k): v for k, v in descriptions.items()}
        if stock_code in codes_str:
            recs = recommend_products(
                stock_code,
                nn_model,
                codes_str,
                product_matrix,
                desc_str,
                top_n=top_n,
            )

    # Path B: co-purchase fallback from transaction data (no model files needed)
    if len(recs) == 0:
        with st.spinner("Computing similar products from purchase history..."):
            buyers = set(
                df.loc[df["StockCode"].astype(str) == stock_code, "CustomerID"].unique()
            )
            if len(buyers) == 0:
                st.warning("No customers found for this product.")
            else:
                co = (
                    df[
                        df["CustomerID"].isin(buyers)
                        & (df["StockCode"].astype(str) != stock_code)
                    ]
                    .groupby(["StockCode", "Description"], as_index=False)
                    .agg(
                        Shared_Customers=("CustomerID", "nunique"),
                        Total_Qty=("Quantity", "sum"),
                    )
                )
                co["Similarity"] = (co["Shared_Customers"] / max(len(buyers), 1)).round(4)
                co = co.sort_values(
                    ["Shared_Customers", "Total_Qty"], ascending=False
                ).head(top_n)
                recs = co.rename(columns={"Shared_Customers": "Shared Customers"})[
                    ["StockCode", "Description", "Similarity", "Shared Customers"]
                ]

    if len(recs):
        st.subheader("Recommended Similar Products")
        st.dataframe(recs, use_container_width=True)

        fig = px.bar(
            recs,
            x="Similarity",
            y="Description",
            orientation="h",
            color="Similarity",
            color_continuous_scale="Tealgrn",
            title="Similarity / Co-purchase Score",
        )
        fig.update_layout(
            height=max(320, 40 * len(recs)),
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No recommendations found for this product.")

    st.markdown("---")
    st.subheader("How it works")
    st.markdown(
        """
        1. Identify all customers who bought the selected product.
        2. Find other products those same customers also bought (co-purchase).
        3. Rank by shared-customer rate (and quantity) — this is item-based collaborative filtering.
        4. If a trained cosine-similarity model is present under `outputs/models/`, that is used first.
        """
    )

# -----------------------------------------------------------------------------
# PAGE 5: Interactive Insights
# -----------------------------------------------------------------------------
elif page == "📈 Interactive Insights":
    st.header("Interactive Dashboard Filters")
    st.markdown("Filter the cleaned transactions and explore metrics dynamically.")

    # Filters
    countries = sorted(df["Country"].unique())
    selected_countries = st.multiselect("Country", countries, default=["United Kingdom"] if "United Kingdom" in countries else countries[:3])

    min_date = df["InvoiceDate"].min().date()
    max_date = df["InvoiceDate"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    if len(date_range) == 2:
        start, end = date_range
    else:
        start, end = min_date, max_date

    mask = (
        df["Country"].isin(selected_countries)
        & (df["InvoiceDate"].dt.date >= start)
        & (df["InvoiceDate"].dt.date <= end)
    )
    filtered = df.loc[mask]

    if len(filtered) == 0:
        st.warning("No data for the selected filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Revenue", f"£{filtered['TotalPrice'].sum():,.0f}")
        c2.metric("Orders", f"{filtered['InvoiceNo'].nunique():,}")
        c3.metric("Customers", f"{filtered['CustomerID'].nunique():,}")
        c4.metric("Avg Order Value", f"£{(filtered.groupby('InvoiceNo')['TotalPrice'].sum().mean()):,.2f}")

        col1, col2 = st.columns(2)
        with col1:
            daily = filtered.set_index("InvoiceDate").resample("D")["TotalPrice"].sum().reset_index()
            fig = px.line(daily, x="InvoiceDate", y="TotalPrice", title="Daily Revenue (filtered)")
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            top_p = (
                filtered.groupby("Description")["TotalPrice"]
                .sum()
                .nlargest(10)
                .reset_index()
            )
            fig = px.bar(top_p, x="TotalPrice", y="Description", orientation="h", title="Top Products (filtered)")
            fig.update_layout(height=350, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Filtered Transactions (sample)")
        st.dataframe(filtered.head(100), use_container_width=True)

        # Download
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered data (CSV)", csv, "filtered_retail.csv", "text/csv")

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Shopper Spectrum · Online Retail EDA & ML · Streamlit")
