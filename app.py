from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.dataset as ds

st.set_page_config(
    page_title="Rwanda Export Navigator",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
GOLD = ROOT / "data/gold/export_opportunities_hs4"
SILVER = ROOT / "data/silver"
OUTPUTS = ROOT / "outputs"
CSV_FILE = OUTPUTS / "top_100_export_opportunities_hs4.csv"

px.defaults.template = "plotly_white"

px.defaults.color_discrete_sequence = [
    "#00843D",
    "#00A1DE",
    "#FAD201",
    "#14B8A6",
    "#6366F1",
    "#F97316"
]

st.markdown("""
<style>
.stApp {
    background-color: #f4f7f9;
}
.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}
.hero {
    background: linear-gradient(
        120deg, #103d32, #00843D, #0077a8
    );
    padding: 40px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 42px;
}
.hero p {
    color: #e0f2e9;
    font-size: 18px;
}
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e8f0;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}
[data-testid="stMetricValue"] {
    color: #00843D;
    font-weight: bold;
}
[data-testid="stMetricLabel"] {
    color: #103d32;
}
.section-title {
    font-size: 26px;
    font-weight: 700;
    color: #103d32;
    margin-top: 25px;
    margin-bottom: 15px;
}
.info-card {
    background-color: white;
    padding: 24px;
    border-radius: 15px;
    border-left: 5px solid #00843D;
    margin-bottom: 15px;
    color: #103d32;
}
.footer {
    text-align: center;
    color: #64748b;
    padding: 30px;
    margin-top: 30px;
    border-top: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


def clean_codes(series):
    return (
        series.astype("string")
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
    )


@st.cache_data(show_spinner=False)
def load_opportunities():
    from pathlib import Path

    root = Path(__file__).resolve().parent

    GOLD = root / "data/gold/export_opportunities_hs4"
    CSV_FILE = root / "outputs/top_100_export_opportunities_hs4.csv"


    if GOLD.exists():
        try:
            df = pd.read_parquet(GOLD)
            source = "Full Gold-layer dataset"
        except Exception:
            df = pd.read_csv(
                CSV_FILE,
                dtype={"hs4": str}
            )
            source = "Top 100 recommendations"

    elif CSV_FILE.exists():
        df = pd.read_csv(
            CSV_FILE,
            dtype={"hs4": str}
        )
        source = "Top 100 recommendations"

    else:
        return pd.DataFrame(), "No data found"

    if "hs4" not in df.columns:
        if "product_code" in df.columns:
            df = df.rename(
                columns={"product_code": "hs4"}
            )

    df["hs4"] = clean_codes(df["hs4"])

    numeric_columns = [
        "year", "rca", "density",
        "total_imports", "import_growth",
        "rwanda_exports", "rwanda_market_share",
        "remaining_market", "opportunity_score",
        "density_score", "demand_score",
        "growth_score", "trade_bloc_score",
        "eac", "comesa", "afcfta"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df.sort_values(
        "opportunity_score",
        ascending=False
    ), source


@st.cache_data(show_spinner=False)
def load_density():

    path = SILVER / "product_density_hs4"

    if not path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(path)

    if "country_code" in df.columns:
        df = df[
            df["country_code"].astype(str) == "646"
        ]

    if "product_code" not in df.columns:
        df = df.rename(
            columns={"hs4": "product_code"}
        )

    df["product_code"] = clean_codes(
        df["product_code"]
    )

    return df


@st.cache_data(show_spinner=False)
def load_historical_rca():

    path = SILVER / "rca_hs4"

    if not path.exists():
        return pd.DataFrame()

    dataset = ds.dataset(
        path,
        format="parquet",
        partitioning="hive",
        exclude_invalid_files=True
    )

    columns = dataset.schema.names

    country_column = next(
        (
            c for c in [
                "country_code", "exporter",
                "country", "exporter_code"
            ]
            if c in columns
        ),
        None
    )

    if country_column is None:
        return pd.DataFrame()

    country_type = str(
        dataset.schema.field(country_column).type
    )

    if "string" in country_type:
        condition = ds.field(country_column).isin(
            ["646", "RWA", "Rwanda"]
        )
    else:
        condition = ds.field(country_column) == 646

    df = dataset.to_table(
        filter=condition
    ).to_pandas()

    for name in ["hs4", "product_code", "product"]:
        if name in df.columns:
            df = df.rename(columns={name: "hs4"})
            df["hs4"] = clean_codes(df["hs4"])
            break

    return df


@st.cache_data(show_spinner=False)
def load_proximity(product, year, limit):

    path = SILVER / "product_proximity_hs4"

    if not path.exists():
        return pd.DataFrame()

    dataset = ds.dataset(
        path,
        format="parquet",
        partitioning="hive",
        exclude_invalid_files=True
    )

    type_i = str(
        dataset.schema.field("product_i").type
    )

    type_j = str(
        dataset.schema.field("product_j").type
    )

    value_i = (
        product if "string" in type_i
        else int(product)
    )

    value_j = (
        product if "string" in type_j
        else int(product)
    )

    condition = (
        (ds.field("product_i") == value_i)
        |
        (ds.field("product_j") == value_j)
    )

    if "year" in dataset.schema.names:

        year_type = str(
            dataset.schema.field("year").type
        )

        year_value = (
            str(year) if "string" in year_type
            else int(year)
        )

        condition = condition & (
            ds.field("year") == year_value
        )

    df = dataset.to_table(
        filter=condition
    ).to_pandas()

    if df.empty:
        return df

    df["product_i"] = clean_codes(df["product_i"])
    df["product_j"] = clean_codes(df["product_j"])

    df["related_product"] = np.where(
        df["product_i"] == product,
        df["product_j"],
        df["product_i"]
    )

    df = df[
        df["related_product"] != product
    ].dropna(subset=["proximity"])

    return (
        df.sort_values(
            "proximity",
            ascending=False
        )
        .drop_duplicates("related_product")
        .head(limit)
    )


def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def chart(fig, height=450):

    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Arial",
            size=13,
            color="#334155"
        ),
        margin=dict(l=30, r=30, t=65, b=30),
        title_font_size=20,
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displaylogo": False,
            "scrollZoom": True,
            "responsive": True
        }
    )


def download_data(df, filename, label):

    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True
    )


def top_markets(df):

    return (
        df.groupby("market_name")
        .agg(
            opportunities=("hs4", "count"),
            average_score=("opportunity_score", "mean"),
            best_score=("opportunity_score", "max"),
            total_demand=("total_imports", "sum")
        )
        .reset_index()
        .sort_values(
            "average_score",
            ascending=False
        )
    )


def top_products(df):

    return (
        df.groupby("hs4")
        .agg(
            average_score=("opportunity_score", "mean"),
            best_score=("opportunity_score", "max"),
            density=("density", "mean"),
            rca=("rca", "mean"),
            markets=("market_name", "nunique")
        )
        .reset_index()
        .sort_values(
            "best_score",
            ascending=False
        )
    )


def horizontal_bar(df, x, y, title, color=None):

    fig = px.bar(
        df.sort_values(x),
        x=x,
        y=y,
        color=color,
        orientation="h",
        title=title
    )

    fig.update_yaxes(type="category")

    chart(fig, max(450, len(df) * 28))


with st.spinner("Loading Rwanda export intelligence..."):

    try:
        data, source = load_opportunities()
    except Exception as error:
        st.error(str(error))
        st.stop()


if data.empty:
    st.error("No export opportunity data found.")
    st.stop()


required_columns = [
    "hs4", "market_name", "year",
    "rca", "density", "total_imports",
    "opportunity_score", "priority"
]

missing = [
    c for c in required_columns
    if c not in data.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

data = data.dropna(
    subset=[
        "year", "hs4", "market_name",
        "opportunity_score"
    ]
).copy()

if data.empty:
    st.error("No valid recommendation records.")
    st.stop()

data["priority"] = (
    data["priority"]
    .fillna("Unclassified")
    .astype(str)
)

for column in [
    "import_growth", "rwanda_exports",
    "remaining_market", "rwanda_market_share"
]:
    if column not in data.columns:
        data[column] = np.nan


with st.sidebar:

    st.title("Rwanda Export Navigator")

    st.caption(
        "Export Intelligence and Decision Support"
    )

    page = st.radio(
        "Navigation",
        [
            "Executive Overview",
            "Historical Trade Analysis",
            "Product Space",
            "Market Intelligence",
            "Opportunity Explorer",
            "Regional Trade Blocs",
            "EAC Country Comparison",
            "Big Data Architecture",
            "Reports and Downloads",
            "About the Project"
        ]
    )

    st.divider()

    st.subheader("Global Filters")

    years = sorted(
        data["year"].astype(int).unique()
    )

    selected_year = st.selectbox(
        "Recommendation year",
        years,
        index=len(years) - 1
    )

    year_data = data[
        data["year"] == selected_year
    ]

    selected_markets = st.multiselect(
        "Destination markets",
        sorted(year_data["market_name"].unique())
    )

    priorities = sorted(
        year_data["priority"].unique()
    )

    selected_priorities = st.multiselect(
        "Opportunity priority",
        priorities,
        default=priorities
    )

    score_min = float(
        data["opportunity_score"].min()
    )

    score_max = float(
        data["opportunity_score"].max()
    )

    if score_min < score_max:

        minimum_score = st.slider(
            "Minimum opportunity score",
            score_min,
            score_max,
            score_min
        )

    else:
        minimum_score = score_min

    top_n = st.select_slider(
        "Number of displayed results",
        options=[
            3, 5, 10, 15, 20,
            30, 50, 75, 100
        ],
        value=15
    )

    st.divider()
    st.caption("CEPII BACI International Trade Data")
    st.caption(source)

    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()


filtered = year_data.copy()

if selected_markets:
    filtered = filtered[
        filtered["market_name"].isin(
            selected_markets
        )
    ]

filtered = filtered[
    filtered["priority"].isin(
        selected_priorities
    )
]

filtered = filtered[
    filtered["opportunity_score"] >= minimum_score
].sort_values(
    "opportunity_score",
    ascending=False
)

if filtered.empty and page in [
    "Executive Overview",
    "Market Intelligence",
    "Opportunity Explorer",
    "Regional Trade Blocs"
]:
    st.warning("No opportunities match your filters.")
    st.stop()


if page == "Executive Overview":

    st.markdown("""
    <div class="hero">
        <h1>Rwanda Export Navigator</h1>
        <p>
        Discover promising products, identify attractive
        African markets and explore export diversification.
        </p>
        <p>
        Big Data Analytics | International Trade |
        Product Space Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        f"Analysis year: {selected_year} | {source}"
    )

    a, b, c, d = st.columns(4)

    a.metric("Export Opportunities", f"{len(filtered):,}")

    b.metric(
        "Potential Products",
        filtered["hs4"].nunique()
    )

    c.metric(
        "Destination Markets",
        filtered["market_name"].nunique()
    )

    d.metric(
        "Highest Score",
        f"{filtered['opportunity_score'].max():.2f}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Average Density",
        f"{filtered['density'].mean():.4f}"
    )

    b.metric(
        "Average Score",
        f"{filtered['opportunity_score'].mean():.2f}"
    )

    c.metric(
        "High Priority",
        int(
            filtered["priority"]
            .str.lower()
            .eq("high")
            .sum()
        )
    )

    d.metric("Analysis Year", selected_year)

    section("African Export Opportunity Map")

    map_metric = st.selectbox(
        "Map indicator",
        [
            "average_score",
            "best_score",
            "opportunities"
        ]
    )

    if "market_iso3" in filtered.columns:

        market_map = (
            filtered.groupby(
                ["market_name", "market_iso3"]
            )
            .agg(
                opportunities=("hs4", "count"),
                average_score=("opportunity_score", "mean"),
                best_score=("opportunity_score", "max")
            )
            .reset_index()
        )

        fig = px.choropleth(
            market_map,
            locations="market_iso3",
            locationmode="ISO-3",
            color=map_metric,
            hover_name="market_name",
            scope="africa",
            color_continuous_scale="YlGnBu"
        )

    else:

        fig = px.choropleth(
            top_markets(filtered),
            locations="market_name",
            locationmode="country names",
            color=map_metric,
            scope="africa",
            color_continuous_scale="YlGnBu"
        )

    fig.add_trace(go.Scattergeo(
        lat=[-1.9403],
        lon=[29.8739],
        mode="markers+text",
        text=["Rwanda"],
        textposition="top center",
        textfont=dict(
            size=16,
            color="#B91C1C",
            family="Arial Black"
        ),
        marker=dict(
            size=14,
            color="#DC2626",
            symbol="star",
            line=dict(
                width=2,
                color="white"
            )
        ),
        name="Rwanda - Export Origin",
        hovertemplate=(
            "<b>Rwanda</b><br>"
            "Export Origin Country"
            "<extra></extra>"
        )
    ))

    fig.update_geos(
        scope="africa",
        showcountries=True,
        countrycolor="#64748B",
        showland=True,
        landcolor="#E2E8F0",
        showocean=True,
        oceancolor="#DBEAFE",
        projection_type="natural earth"
    )

    chart(fig, 550)

    section("Highest Ranked Export Opportunities")

    top = filtered.head(top_n).copy()

    top["opportunity"] = (
        top["hs4"] + " - " + top["market_name"]
    )

    horizontal_bar(
        top,
        "opportunity_score",
        "opportunity",
        f"Top {len(top)} Export Opportunities",
        "priority"
    )

    left, right = st.columns(2)

    with left:

        horizontal_bar(
            top_markets(filtered).head(top_n),
            "average_score",
            "market_name",
            "Most Attractive Markets",
            "average_score"
        )

    with right:

        horizontal_bar(
            top_products(filtered).head(top_n),
            "best_score",
            "hs4",
            "Most Promising Products",
            "density"
        )

    section("Opportunity Score Distribution")

    left, right = st.columns(2)

    with left:

        chart(px.histogram(
            filtered,
            x="opportunity_score",
            nbins=40,
            title="Opportunity Score Distribution"
        ))

    with right:

        priorities = (
            filtered["priority"]
            .value_counts()
            .rename_axis("priority")
            .reset_index(name="count")
        )

        chart(px.pie(
            priorities,
            names="priority",
            values="count",
            hole=0.65,
            title="Priority Distribution"
        ))

    section("Market Demand and Export Feasibility")

    sample = filtered.head(3000).copy()

    sample["demand_size"] = (
        sample["total_imports"]
        .fillna(0)
        .clip(lower=0)
    )

    size_column = (
        "demand_size"
        if sample["demand_size"].max() > 0
        else None
    )

    chart(px.scatter(
        sample,
        x="density",
        y="opportunity_score",
        size=size_column,
        color="priority",
        hover_data=["hs4", "market_name", "rca"],
        size_max=45,
        title="Density, Demand and Opportunity Score"
    ), 550)

    st.caption(
        "Displays up to 3,000 highest-ranked opportunities."
    )

    correlation = filtered[
        [
            "rca", "density", "total_imports",
            "import_growth", "opportunity_score"
        ]
    ].corr()

    chart(px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Correlation Between Export Indicators"
    ), 500)

    section("Recommended Opportunities")

    st.dataframe(
        filtered.head(top_n),
        use_container_width=True,
        hide_index=True
    )

    download_data(
        filtered,
        "filtered_opportunities.csv",
        "Download Filtered Opportunities"
    )

elif page == "Historical Trade Analysis":

    st.title("Historical Trade Analysis")

    st.write(
        "Explore Rwanda's export capabilities "
        "using annual BACI trade data."
)

    try:
        historical = load_historical_rca()
    except Exception as error:
        st.warning(str(error))
        historical = pd.DataFrame()

    if historical.empty:

        st.warning("Historical RCA data is unavailable.")

    elif not {
        "year", "hs4", "rca"
    }.issubset(historical.columns):

        st.warning("Historical RCA columns need adjustment.")
        st.write(historical.columns.tolist())

    else:

        historical["year"] = pd.to_numeric(
            historical["year"],
            errors="coerce"
        )

        historical["rca"] = pd.to_numeric(
            historical["rca"],
            errors="coerce"
        )

        historical = historical.dropna(
            subset=["year", "rca", "hs4"]
        )

        if historical.empty:
            st.warning("No valid historical records.")
            st.stop()

        historical["year"] = (
            historical["year"].astype(int)
        )

        min_year = int(historical["year"].min())
        max_year = int(historical["year"].max())

        if min_year < max_year:

            year_range = st.slider(
                "Historical analysis period",
                min_year,
                max_year,
                (min_year, max_year)
            )

        else:
            year_range = (min_year, max_year)

        historical = historical[
            historical["year"].between(*year_range)
        ].copy()

        historical = historical.drop_duplicates(
            subset=["year", "hs4"]
        )

        historical["competitive"] = (
            historical["rca"] >= 1
        ).astype(int)

        annual = (
            historical.groupby("year")
            .agg(
                recorded_products=("hs4", "nunique"),
                competitive_products=("competitive", "sum"),
                average_rca=("rca", "mean")
            )
            .reset_index()
        )

        a, b, c = st.columns(3)

        a.metric(
            "Historical Years",
            annual["year"].nunique()
        )

        b.metric(
            "Distinct Products",
            historical["hs4"].nunique()
        )

        c.metric(
            "Latest Competitive Products",
            int(annual.iloc[-1]["competitive_products"])
        )

        section("Export Capability Evolution")

        fig = px.line(
            annual,
            x="year",
            y=[
                "recorded_products",
                "competitive_products"
            ],
            markers=True,
            title="Recorded and Competitive Products"
        )

        fig.update_xaxes(dtick=1)

        chart(fig, 500)

        chart(px.area(
            annual,
            x="year",
            y="competitive_products",
            title="Evolution of Comparative Advantage"
        ))

        chart(px.line(
            annual,
            x="year",
            y="average_rca",
            markers=True,
            title="Average RCA Over Time"
        ))

        value_column = next(
            (
                c for c in [
                    "export_value",
                    "product_exports",
                    "country_product_exports",
                    "exports",
                    "trade_value",
                    "x_cp"
                ]
                if c in historical.columns
            ),
            None
        )

        if value_column:

            historical[value_column] = pd.to_numeric(
                historical[value_column],
                errors="coerce"
            )

            exports = (
                historical.groupby("year")[value_column]
                .sum(min_count=1)
                .reset_index()
            )

            chart(px.line(
                exports,
                x="year",
                y=value_column,
                markers=True,
                title="Annual Export Value"
            ))

            st.caption(
                "Trade values retain their source units."
            )

        section("Animated Annual Product Ranking")

        animation = (
            historical.sort_values(
                ["year", "rca"],
                ascending=[True, False]
            )
            .groupby("year")
            .head(top_n)
            .copy()
        )

        animation["rank"] = (
            animation.groupby("year")
            .cumcount() + 1
        )

        animation["year"] = (
            animation["year"].astype(str)
        )

        fig = px.bar(
            animation,
            x="rca",
            y="rank",
            animation_frame="year",
            orientation="h",
            color="rca",
            text="hs4",
            hover_data=["hs4"],
            color_continuous_scale="Greens",
            range_x=[
                0,
                max(1, animation["rca"].max() * 1.15)
            ],
            title="Annual RCA Ranking"
        )

        fig.update_yaxes(
            autorange="reversed",
            dtick=1
        )

        chart(fig, max(600, top_n * 25))

        section("Individual Product RCA History")

        products = sorted(
            historical["hs4"].unique()
        )

        selected_products = st.multiselect(
            "Select products to compare",
            products,
            default=products[:3]
        )

        history = historical[
            historical["hs4"].isin(selected_products)
        ].sort_values("year")

        fig = px.line(
            history,
            x="year",
            y="rca",
            color="hs4",
            markers=True,
            title="Historical RCA by Product"
        )

        fig.add_hline(
            y=1,
            line_dash="dash",
            annotation_text="RCA = 1"
        )

        chart(fig, 500)

        comparison_year = st.selectbox(
            "Choose a comparison year",
            sorted(historical["year"].unique())
        )

        comparison = historical[
            historical["year"] == comparison_year
        ].nlargest(top_n, "rca")

        horizontal_bar(
            comparison,
            "rca",
            "hs4",
            f"Leading Products in {comparison_year}",
            "rca"
        )

        download_data(
            historical,
            "historical_rca.csv",
            "Download Historical RCA Data"
        )

    st.info(
        "BACI provides annual observations. "
        "Monthly trade observations are unavailable."
    )


elif page == "Product Space":

    st.title("Product Space Analysis")

    st.write(
        "Explore relationships between products "
        "and Rwanda's existing export capabilities."
    )

    try:
        density = load_density()
    except Exception as error:
        st.warning(str(error))
        density = pd.DataFrame()

    required = {
        "year", "product_code", "rca", "density"
    }

    if density.empty:

        st.warning("Product density data is unavailable.")

    elif not required.issubset(density.columns):

        st.warning("Product density columns need adjustment.")
        st.write(density.columns.tolist())

    else:

        density = density.dropna(
            subset=list(required)
        )

        if density.empty:
            st.warning("No valid density records.")
            st.stop()

        density_years = sorted(
            density["year"].astype(int).unique()
        )

        density_year = st.selectbox(
            "Product space analysis year",
            density_years,
            index=len(density_years) - 1
        )

        density = density[
            density["year"] == density_year
        ].copy()

        density["status"] = np.where(
            density["rca"] >= 1,
            "Existing comparative advantage",
            "Potential diversification"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Products Analysed",
            density["product_code"].nunique()
        )

        b.metric(
            "Competitive Products",
            density.loc[
                density["rca"] >= 1,
                "product_code"
            ].nunique()
        )

        c.metric(
            "Potential Products",
            density.loc[
                density["rca"] < 1,
                "product_code"
            ].nunique()
        )

        section("RCA versus Product Density")

        fig = px.scatter(
            density,
            x="density",
            y="rca",
            color="status",
            hover_name="product_code",
            title="Product Diversification Landscape"
        )

        fig.add_hline(
            y=1,
            line_dash="dash",
            annotation_text="RCA threshold"
        )

        chart(fig, 550)

        left, right = st.columns(2)

        with left:

            chart(px.histogram(
                density,
                x="density",
                color="status",
                nbins=40,
                title="Product Density Distribution"
            ))

        with right:

            counts = (
                density["status"]
                .value_counts()
                .rename_axis("status")
                .reset_index(name="count")
            )

            chart(px.pie(
                counts,
                names="status",
                values="count",
                hole=0.6,
                title="Existing and Potential Products"
            ))

        section("Highest Density Potential Products")

        potential = density[
            density["rca"] < 1
        ].nlargest(top_n, "density")

        horizontal_bar(
            potential,
            "density",
            "product_code",
            "Leading Diversification Candidates",
            "density"
        )

        section("Interactive Product Proximity Network")

        products = (
            density.sort_values(
                "density",
                ascending=False
            )["product_code"]
            .drop_duplicates()
            .tolist()
        )

        selected_product = st.selectbox(
            "Select an HS4 product",
            products
        )

        neighbours = st.select_slider(
            "Number of related products",
            options=[3, 5, 10, 15, 20, 30, 50],
            value=15
        )

        try:

            related = load_proximity(
                selected_product,
                density_year,
                neighbours
            )

        except Exception as error:

            st.warning(str(error))
            related = pd.DataFrame()

        if related.empty:

            st.warning(
                "No proximity relationships found "
                "for the selected product and year."
            )

        else:

            angles = np.linspace(
                0,
                2 * np.pi,
                len(related),
                endpoint=False
            )

            positions = {}

            for angle, (_, row) in zip(
                angles,
                related.iterrows()
            ):

                radius = 1.4 - row["proximity"]

                positions[row["related_product"]] = (
                    radius * np.cos(angle),
                    radius * np.sin(angle)
                )

            fig = go.Figure()

            for _, row in related.iterrows():

                x, y = positions[
                    row["related_product"]
                ]

                fig.add_trace(go.Scatter(
                    x=[0, x],
                    y=[0, y],
                    mode="lines",
                    line=dict(
                        width=1 + 5 * row["proximity"],
                        color="#94a3b8"
                    ),
                    hoverinfo="skip",
                    showlegend=False
                ))

            fig.add_trace(go.Scatter(
                x=[0],
                y=[0],
                mode="markers+text",
                text=[selected_product],
                textposition="top center",
                marker=dict(
                    size=45,
                    color="#00843D"
                ),
                name="Selected product"
            ))

            fig.add_trace(go.Scatter(
                x=[
                    positions[p][0]
                    for p in related["related_product"]
                ],
                y=[
                    positions[p][1]
                    for p in related["related_product"]
                ],
                mode="markers+text",
                text=related["related_product"],
                textposition="top center",
                customdata=related["proximity"],
                hovertemplate=(
                    "Product: %{text}<br>"
                    "Proximity: %{customdata:.4f}"
                    "<extra></extra>"
                ),
                marker=dict(
                    size=15 + 35 * related["proximity"],
                    color=related["proximity"],
                    colorscale="Viridis",
                    showscale=True
                ),
                name="Related products"
            ))

            fig.update_layout(
                title="Product Relationship Network",
                xaxis=dict(visible=False),
                yaxis=dict(
                    visible=False,
                    scaleanchor="x",
                    scaleratio=1
                )
            )

            chart(fig, 650)

            st.caption(
                "Node positions are illustrative. "
                "Thicker edges indicate stronger proximity."
            )

            horizontal_bar(
                related,
                "proximity",
                "related_product",
                "Strength of Product Relationships",
                "proximity"
            )

            fig = go.Figure(go.Heatmap(
                z=[related["proximity"].tolist()],
                x=related["related_product"].tolist(),
                y=[selected_product],
                colorscale="Viridis",
                zmin=0,
                zmax=1
            ))

            fig.update_layout(
                title="Selected Product Proximity Heatmap"
            )

            chart(fig, 300)

            st.dataframe(
                related[
                    ["related_product", "proximity"]
                ],
                hide_index=True,
                use_container_width=True
            )

            download_data(
                related,
                "product_relationships.csv",
                "Download Product Relationships"
            )


elif page == "Market Intelligence":

    st.title("African Market Intelligence")

    st.write(
        "Identify attractive destination markets "
        "using import demand, growth and export scores."
    )

    markets = top_markets(filtered)

    a, b, c = st.columns(3)

    a.metric(
        "Available Markets",
        filtered["market_name"].nunique()
    )

    b.metric(
        "Highest Average Score Market",
        markets.iloc[0]["market_name"]
    )

    c.metric(
        "Highest Average Score",
        f"{markets.iloc[0]['average_score']:.2f}"
    )

    section("Market Ranking")

    ranking_metric = st.selectbox(
        "Rank markets by",
        [
            "average_score",
            "best_score",
            "opportunities",
            "total_demand"
        ]
    )

    market_rank = markets.nlargest(
        top_n,
        ranking_metric
    )

    horizontal_bar(
        market_rank,
        ranking_metric,
        "market_name",
        "Leading African Markets",
        ranking_metric
    )

    positive_demand = market_rank[
        market_rank["total_demand"] > 0
    ]

    if not positive_demand.empty:

        chart(px.treemap(
            positive_demand,
            path=["market_name"],
            values="total_demand",
            color="average_score",
            color_continuous_scale="RdYlGn",
            title="Market Demand Treemap"
        ), 500)

    section("Individual Market Explorer")

    selected_market = st.selectbox(
        "Choose a destination market",
        sorted(filtered["market_name"].unique())
    )

    market_data = filtered[
        filtered["market_name"] == selected_market
    ].copy()

    a, b, c = st.columns(3)

    a.metric(
        "Potential Products",
        market_data["hs4"].nunique()
    )

    b.metric(
        "Average Opportunity Score",
        f"{market_data['opportunity_score'].mean():.2f}"
    )

    c.metric(
        "Candidate Import Demand",
        f"{market_data['total_imports'].sum():,.2f}"
    )

    st.caption(
        "Import demand covers candidate products "
        "and retains the source units."
    )

    left, right = st.columns(2)

    with left:

        horizontal_bar(
            market_data.head(top_n),
            "opportunity_score",
            "hs4",
            f"Leading Products for {selected_market}",
            "density"
        )

    with right:

        horizontal_bar(
            market_data.nlargest(
                top_n,
                "total_imports"
            ),
            "total_imports",
            "hs4",
            "Products with Highest Import Demand",
            "total_imports"
        )

    growth_data = market_data.dropna(
        subset=["import_growth", "total_imports"]
    )

    growth_data = growth_data[
        growth_data["total_imports"] > 0
    ]

    if not growth_data.empty:

        fig = px.scatter(
            growth_data,
            x="total_imports",
            y="import_growth",
            color="opportunity_score",
            hover_name="hs4",
            log_x=True,
            title="Import Demand versus Import Growth"
        )

        fig.add_hline(y=0, line_dash="dash")

        chart(fig, 550)

    chart(px.box(
        market_data,
        x="priority",
        y="opportunity_score",
        color="priority",
        title=f"Score Distribution in {selected_market}"
    ))

    section("Market Recommendations")

    st.dataframe(
        market_data.head(top_n),
        use_container_width=True,
        hide_index=True
    )

    download_data(
        market_data,
        "market_opportunities.csv",
        "Download Market Recommendations"
    )

elif page == "Opportunity Explorer":

    st.title("Export Opportunity Explorer")

    search = st.text_input(
        "Search by HS4 product code or country",
        placeholder="Example: 0901 or Kenya"
)

    results = filtered.copy()

    if search:

        results = results[
            results["hs4"].str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
            |
            results["market_name"].str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ]

    if results.empty:

        st.warning("No matching recommendations.")

    else:

        sort_options = [
            c for c in [
                "opportunity_score",
                "density",
                "total_imports",
                "import_growth",
                "remaining_market",
                "rca"
            ]
            if results[c].notna().any()
        ]

        sort_metric = st.selectbox(
            "Sort opportunities by",
            sort_options
        )

        results = results.sort_values(
            sort_metric,
            ascending=False
        ).reset_index(drop=True)

        results["rank"] = np.arange(
            1,
            len(results) + 1
        )

        st.metric(
            "Matching Opportunities",
            f"{len(results):,}"
        )

        columns = [
            "rank", "hs4", "market_name",
            "rca", "density", "total_imports",
            "import_growth", "opportunity_score",
            "priority"
        ]

        st.dataframe(
            results[columns].head(top_n),
            use_container_width=True,
            hide_index=True
        )

        section("Individual Opportunity Profile")

        choices = results.head(500).copy()

        choices["label"] = (
            choices["rank"].astype(str)
            + ". "
            + choices["hs4"]
            + " - "
            + choices["market_name"]
        )

        selected = st.selectbox(
            "Choose an opportunity",
            choices["label"].tolist()
        )

        opportunity = choices[
            choices["label"] == selected
        ].iloc[0]

        left, right = st.columns([1, 2])

        with left:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=float(
                    opportunity["opportunity_score"]
                ),
                title=dict(text="Opportunity Score"),
                gauge=dict(
                    axis=dict(range=[
                        min(0, score_min),
                        max(100, score_max)
                    ]),
                    bar=dict(color="#00843D")
                )
            ))

            chart(fig, 350)

        with right:

            st.subheader(
                f"{opportunity['hs4']} - "
                f"{opportunity['market_name']}"
            )

            a, b = st.columns(2)

            a.metric(
                "Product Density",
                f"{opportunity['density']:.4f}"
            )

            b.metric(
                "RCA",
                f"{opportunity['rca']:.4f}"
            )

            a.metric(
                "Market Demand",
                f"{opportunity['total_imports']:,.2f}"
            )

            b.metric(
                "Import Growth",
                f"{opportunity['import_growth']:.2f}"
            )

            st.write(
                "Priority:",
                opportunity["priority"]
            )

            st.write(
                "Main supplier:",
                opportunity.get(
                    "main_supplier",
                    "Not available"
                )
            )

        section("Opportunity Score Components")

        components = []

        for column in [
            "density_score",
            "rca_score",
            "demand_score",
            "growth_score",
            "trade_bloc_score"
        ]:

            if (
                column in opportunity.index
                and pd.notna(opportunity[column])
            ):

                components.append({
                    "Component": (
                        column.replace("_", " ").title()
                    ),
                    "Score": opportunity[column]
                })

        if components:

            chart(px.bar(
                pd.DataFrame(components),
                x="Component",
                y="Score",
                color="Component",
                text="Score",
                title="Recommendation Score Components"
            ))

        section("Current Market Presence")

        exports = opportunity["rwanda_exports"]
        imports = opportunity["total_imports"]

        if (
            pd.notna(exports)
            and pd.notna(imports)
            and imports > 0
            and 0 <= exports <= imports
        ):

            fig = go.Figure(go.Pie(
                labels=["Rwanda", "Other suppliers"],
                values=[exports, imports - exports],
                hole=0.65,
                marker=dict(
                    colors=["#00843D", "#cbd5e1"]
                )
            ))

            fig.update_layout(
                title="Current Import Market Composition"
            )

            chart(fig)

        section("Alternative Destination Markets")

        alternatives = filtered[
            filtered["hs4"] == opportunity["hs4"]
        ].head(top_n)

        horizontal_bar(
            alternatives,
            "opportunity_score",
            "market_name",
            "Alternative Markets for Selected Product",
            "priority"
        )

        comparison = results.head(top_n).copy()

        comparison["Product-Market"] = (
            comparison["hs4"]
            + " - "
            + comparison["market_name"]
        )

        chart(px.scatter(
            comparison,
            x="density",
            y="opportunity_score",
            color="priority",
            hover_name="Product-Market",
            title="Feasibility and Opportunity Comparison"
        ), 500)

        download_data(
            results,
            "filtered_recommendations.csv",
            "Download Filtered Recommendations"
        )


elif page == "Regional Trade Blocs":

    st.title("Regional Trade Bloc Analysis")

    blocs = {
        "EAC": "eac",
        "COMESA": "comesa",
        "AfCFTA": "afcfta"
    }

    bloc_results = []

    for name, column in blocs.items():

        if column not in filtered.columns:
            continue

        subset = filtered[
            filtered[column] == 1
        ]

        bloc_results.append({
            "Trade Bloc": name,
            "Markets": subset["market_name"].nunique(),
            "Opportunities": len(subset),
            "Average Score":
                subset["opportunity_score"].mean(),
            "Import Demand":
                subset["total_imports"].sum()
        })

    bloc_df = pd.DataFrame(bloc_results)

    if bloc_df.empty:

        st.warning("Trade bloc indicators unavailable.")

    else:

        columns = st.columns(len(bloc_df))

        for i, row in bloc_df.iterrows():

            columns[i].metric(
                row["Trade Bloc"],
                f"{row['Opportunities']:,}",
                f"{row['Markets']} markets",
                delta_color="off"
            )

        left, right = st.columns(2)

        with left:

            chart(px.bar(
                bloc_df,
                x="Trade Bloc",
                y="Opportunities",
                color="Trade Bloc",
                text="Opportunities",
                title="Opportunities by Trade Bloc"
            ))

        with right:

            chart(px.bar(
                bloc_df,
                x="Trade Bloc",
                y="Average Score",
                color="Trade Bloc",
                title="Average Score by Trade Bloc"
            ))

        chart(px.bar(
            bloc_df,
            x="Trade Bloc",
            y="Import Demand",
            color="Trade Bloc",
            title="Candidate Import Demand by Trade Bloc"
        ))

        selected_bloc = st.selectbox(
            "Explore a regional trade bloc",
            bloc_df["Trade Bloc"].tolist()
        )

        bloc_data = filtered[
            filtered[blocs[selected_bloc]] == 1
        ]

        if not bloc_data.empty:

            horizontal_bar(
                top_markets(bloc_data).head(top_n),
                "average_score",
                "market_name",
                f"Leading Markets Within {selected_bloc}",
                "average_score"
            )

            st.dataframe(
                bloc_data.head(top_n),
                use_container_width=True,
                hide_index=True
            )

            download_data(
                bloc_data,
                f"{selected_bloc}_opportunities.csv",
                f"Download {selected_bloc} Recommendations"
            )

        else:

            st.warning("No matching bloc opportunities.")

    st.info(
        "Trade bloc memberships overlap. Membership "
        "does not guarantee preferential tariffs "
        "for every product."
    )


elif page == "EAC Country Comparison":
    st.title("EAC Country Comparison — HS4")
    path = SILVER / "eac_comparison_hs4"
    if not path.exists():
        st.warning("Run src/compare_eac_hs4.py first.")
    else:
        comparison = pd.read_parquet(path)
        years = sorted(comparison["year"].unique())
        year = st.select_slider("Comparison year", options=years, value=years[-1])
        current = comparison[comparison["year"] == year]
        for metric, label in [("total_exports", "Total exports (source units)"), ("exported_products", "Exported products"), ("competitive_products", "Competitive products (RCA ≥ 1)"), ("average_rca", "Average RCA")]:
            chart(px.bar(current.sort_values(metric, ascending=False), x="country_name", y=metric, color="country_name", title=label))
            chart(px.line(comparison.sort_values("year"), x="year", y=metric, color="country_name", markers=True, title=label + " over time"))
        st.dataframe(current, hide_index=True, use_container_width=True)
        download_data(comparison, "eac_comparison_hs4.csv", "Download EAC comparison")


elif page == "Big Data Architecture":

    st.title("Big Data Architecture")

    architecture = [
        (
            "Bronze Layer",
            "Raw BACI trade and reference datasets."
        ),
        (
            "Silver Layer",
            "Cleaned data, RCA, product proximity, "
            "product density and market opportunities."
        ),
        (
            "Gold Layer",
            "Ranked product-market recommendations."
        ),
        (
            "Presentation Layer",
            "Interactive Streamlit and Plotly dashboard."
        )
    ]

    for name, description in architecture:

        st.markdown(
            f"""
            <div class="info-card">
                <h3>{name}</h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    section("Analytical Pipeline")

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=25,
            thickness=25,
            label=[
                "BACI Data",
                "Trade Bloc Data",
                "Data Cleaning",
                "RCA",
                "Product Proximity",
                "Product Density",
                "Market Analysis",
                "Recommendation Engine",
                "Interactive Dashboard"
            ],
            color=[
                "#b87333", "#b87333",
                "#94a3b8", "#94a3b8",
                "#94a3b8", "#94a3b8",
                "#94a3b8", "#d4af37",
                "#00843D"
            ]
        ),
        link=dict(
            source=[0, 1, 2, 2, 3, 3, 4, 5, 6, 7],
            target=[2, 2, 3, 6, 4, 5, 5, 7, 7, 8],
            value=[1] * 10
        )
    ))

    fig.update_layout(
        title="Data Processing and Analytical Workflow"
    )

    chart(fig, 550)

    st.caption(
        "Connections represent processing dependencies, "
        "not measured data volumes."
    )

    section("Data Storage Summary")

    storage = []

    for layer in ["bronze", "silver", "gold"]:

        path = ROOT / "data" / layer

        if path.exists():

            files = [
                f for f in path.rglob("*")
                if f.is_file()
            ]

            storage.append({
                "Layer": layer.title(),
                "Files": len(files),
                "Size MB": sum(
                    f.stat().st_size for f in files
                ) / (1024 ** 2)
            })

    storage_df = pd.DataFrame(storage)

    if not storage_df.empty:

        left, right = st.columns(2)

        with left:

            chart(px.bar(
                storage_df,
                x="Layer",
                y="Size MB",
                color="Layer",
                title="Storage Size by Data Layer"
            ))

        with right:

            chart(px.bar(
                storage_df,
                x="Layer",
                y="Files",
                color="Layer",
                title="Number of Files by Data Layer"
            ))

    section("Processing Performance Benchmark")

    benchmark_path = (
        OUTPUTS / "tables/benchmark_results.csv"
    )

    if benchmark_path.exists():

        benchmark = pd.read_csv(benchmark_path)

        st.dataframe(
            benchmark,
            use_container_width=True,
            hide_index=True
        )

        numeric_columns = (
            benchmark.select_dtypes(
                include=np.number
            ).columns.tolist()
        )

        if numeric_columns:

            x_column = st.selectbox(
                "Benchmark comparison category",
                benchmark.columns.tolist()
            )

            y_column = st.selectbox(
                "Benchmark measurement",
                numeric_columns
            )

            chart(px.bar(
                benchmark,
                x=x_column,
                y=y_column,
                color=x_column,
                title="Big Data Processing Benchmark"
            ))

        download_data(
            benchmark,
            "benchmark_results.csv",
            "Download Benchmark Results"
        )

    else:

        st.warning("Benchmark results were not found.")


elif page == "Reports and Downloads":

    st.title("Reports and Downloads")

    left, right = st.columns(2)

    with left:

        download_data(
            filtered,
            "filtered_opportunities.csv",
            "Download Filtered Opportunities"
        )

        download_data(
            data.head(100),
            "top_100_opportunities.csv",
            "Download Top 100 Opportunities"
        )

    with right:

        download_data(
            data,
            "available_opportunities.csv",
            "Download Available Recommendations"
        )

        download_data(
            top_markets(filtered),
            "market_summary.csv",
            "Download Market Summary"
        )

    section("Generated Research Visualisations — original HS6 analysis")

    figures = sorted(
        (OUTPUTS / "figures").glob("*.png")
    )

    if figures:

        for start in range(0, len(figures), 2):

            columns = st.columns(2)

            for column, figure in zip(
                columns,
                figures[start:start + 2]
            ):

                with column:

                    st.image(
                        str(figure),
                        caption=(
                            figure.stem
                            .replace("_", " ")
                            .title()
                        ),
                        use_container_width=True
                    )

                    st.download_button(
                        label=f"Download {figure.stem}",
                        data=figure.read_bytes(),
                        file_name=figure.name,
                        mime="image/png",
                        key=str(figure)
                    )

    else:

        st.info("Research figures are unavailable.")

    section("Available Research Tables")

    for table in sorted(OUTPUTS.rglob("*.csv")):

        st.download_button(
            label=f"Download {table.stem}",
            data=table.read_bytes(),
            file_name=table.name,
            mime="text/csv",
            key=str(table)
        )


elif page == "About the Project":

    st.title("About Rwanda Export Navigator")

    section("Project Overview")

    st.write(
        "Rwanda Export Navigator is a data-driven "
        "decision-support platform designed to identify "
        "promising export diversification opportunities "
        "for Rwanda within African markets."
    )

    section("Research Objectives")

    st.markdown("""
    - Identify Rwanda's existing comparative advantages.
    - Measure relationships between export products.
    - Evaluate export diversification opportunities.
    - Identify attractive African destination markets.
    - Rank product-market export opportunities.
    - Demonstrate scalable big data processing.
    """)

    section("Revealed Comparative Advantage")

    st.latex(
        r"RCA_{cp}="
        r"\frac{X_{cp}/\sum_p X_{cp}}"
        r"{\sum_c X_{cp}/\sum_{c,p}X_{cp}}"
    )

    st.write(
        "RCA greater than or equal to one indicates "
        "a revealed comparative advantage."
    )

    section("Product Proximity")

    st.latex(
        r"\phi_{ij}=\min\left\{"
        r"P(M_i=1\mid M_j=1),"
        r"P(M_j=1\mid M_i=1)"
        r"\right\}"
    )

    st.write(
        "Product proximity measures relationships "
        "between products based on comparative advantage."
    )

    section("Product Density")

    st.latex(
        r"\omega_{cp}="
        r"\frac{\sum_q\phi_{pq}M_{cq}}"
        r"{\sum_q\phi_{pq}}"
    )

    st.write(
        "Product density measures how closely a potential "
        "export product is related to existing capabilities."
    )

    section("Market Share")

    st.latex(
        r"MarketShare_{cp}="
        r"\frac{RwandaExports_{cp}}"
        r"{TotalImports_{cp}}\times100"
    )

    section("Recommendation System")

    st.write(
        "The recommendation engine integrates product "
        "capabilities, market demand, import growth and "
        "regional trade indicators. The dashboard uses "
        "the scores generated by the analytical pipeline."
    )

    section("Technologies Used")

    technologies = [
        "Python",
        "Apache Spark",
        "PySpark",
        "Pandas",
        "Apache Parquet",
        "PyArrow",
        "Streamlit",
        "Plotly",
        "NumPy",
        "Git and GitHub"
    ]

    columns = st.columns(3)

    for i, technology in enumerate(technologies):

        with columns[i % 3]:

            st.markdown(
                f"""
                <div class="info-card">
                    <strong>{technology}</strong>
                </div>
                """,
                unsafe_allow_html=True
            )

    section("Data Sources")

    st.markdown("""
    - [CEPII BACI](https://www.cepii.fr/)
    - [East African Community](https://www.eac.int/)
    - [COMESA](https://www.comesa.int/)
    - [AfCFTA](https://au-afcfta.org/)
    """)

    section("Limitations")

    st.write(
        "Recommendations are analytical indicators, "
        "not guaranteed commercial outcomes."
    )

    st.write(
        "Historical import growth does not guarantee "
        "future market growth. Product density is "
        "a proxy for productive capabilities."
    )

    st.write(
        "The analysis does not directly measure production "
        "costs, transport costs, firm-level capacity, "
        "product-specific tariffs or regulatory barriers."
    )

    section("Acknowledgement")

    st.write(
        "Developed as part of the Big Data Analytics "
        "project at the African Institute for "
        "Mathematical Sciences, AIMS Rwanda."
    )


st.markdown("""
<div class="footer">
    <strong>Rwanda Export Navigator</strong>
    <br>
    Big Data Analytics | AIMS Rwanda
    <br>
    Data-driven insights for export diversification
    and regional trade development.
</div>
""", unsafe_allow_html=True)