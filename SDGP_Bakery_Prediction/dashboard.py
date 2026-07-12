import streamlit as st
import pandas as pd
import plotly.express as px
from prediction import predict_sales

# --------------------------------------------
# Page Configuration

st.set_page_config(
    page_title="Bakery Sales Prediction Dashboard",
    page_icon="☕",
    layout="wide"
)

# -------------------------------------
# Load Data
coffee = pd.read_csv("cleaned_data/Cleaned_Coffee.csv")
croissant = pd.read_csv("cleaned_data/Cleaned_Croissant.csv")
#prediction = pd.read_csv("predictions/Predicted_Sales.csv")
#accuracy = pd.read_csv("evaluation/model_accuracy.csv")


# Coffee
coffee["Date"] = pd.to_datetime(
    coffee["Date"],
    errors="coerce",
    dayfirst=True
)

# Croissant
croissant["Date"] = pd.to_datetime(
    croissant["Date"],
    errors="coerce",
    dayfirst=True
)

coffee = coffee.dropna(subset=["Date"])
croissant = croissant.dropna(subset=["Date"])

coffee = coffee.sort_values("Date")
croissant = croissant.sort_values("Date")

# Sidebar
st.sidebar.title("Bakery Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Coffee Analysis",
        "Croissant Analysis",
        "Prediction",
        "Model Accuracy"
    ]
)

training_weeks = st.sidebar.slider(
    "Training Period (Weeks)",
    min_value=4,
    max_value=8,
    value=6
)

prediction, accuracy = predict_sales(
    coffee,
    croissant,
    training_weeks
)

st.write(prediction.head())
st.sidebar.write(
    f"Using last {training_weeks} weeks ({training_weeks*7} days) for training."
)

# ---------------------------------
# Date Filter
min_date = coffee["Date"].min()
max_date = coffee["Date"].max()

date_range = st.sidebar.date_input(
    "📅 Select Date Range",
    value=(min_date.date(), max_date.date()),
    min_value=min_date.date(),
    max_value=max_date.date()
)

# Apply filter
if len(date_range) == 2:
    start_date, end_date = date_range

    coffee = coffee[
        (coffee["Date"] >= pd.Timestamp(start_date)) &
        (coffee["Date"] <= pd.Timestamp(end_date))
    ]

    croissant = croissant[
        (croissant["Date"] >= pd.Timestamp(start_date)) &
        (croissant["Date"] <= pd.Timestamp(end_date))
    ]

# -----------------------------------------------
# Home

if page == "Home":

    st.title("☕ Bakery Sales Prediction Dashboard")

    # -------------------------------
    # Calculate KPIs

    total_coffee = coffee.drop(columns="Date").sum().sum()

    total_croissant = croissant["Number Sold"].sum()

    total_days = len(coffee)

    average_coffee = coffee.drop(columns="Date").mean().mean()

    prediction_days = len(prediction)

    best_model = "Random Forest"

    # ------------------------
    # KPI Cards

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "☕ Coffee Sales",
        f"{int(total_coffee):,}"
    )

    c2.metric(
        "🥐 Croissant Sales",
        f"{int(total_croissant):,}"
    )

    c3.metric(
        "📅 Total Days",
        total_days
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "📈 Avg Coffee Sales",
        f"{average_coffee:.1f}"
    )

    c5.metric(
        "🔮 Prediction Days",
        prediction_days
    )

    c6.metric(
        "🤖 Best Model",
        best_model
    )

    st.markdown("---")

    st.subheader("Coffee Dataset")

    coffee_display = coffee.copy()
    coffee_display["Date"] = coffee_display["Date"].dt.strftime("%d-%m-%Y")

    st.dataframe(coffee_display.head())

    st.subheader("Croissant Dataset")

    croissant_display = croissant.copy()
    croissant_display["Date"] = croissant_display["Date"].dt.strftime("%d-%m-%Y")

    st.dataframe(croissant_display.head())




# -------------------------------
# Coffee Analysis

elif page == "Coffee Analysis":

    st.title("Coffee Sales Analysis")

    # ----------------------------------
    # Best Selling Coffees

    coffee_sales = coffee.drop(columns="Date").sum()

    top3 = coffee_sales.sort_values(ascending=False).head(3)

    st.subheader("🏆 Top Selling Coffees")

    for i, (name, sales) in enumerate(top3.items(), start=1):

        medal = ["🥇", "🥈", "🥉"][i-1]

        st.success(
            f"{medal} {name} : {int(sales):,} cups sold"
        )

    products = [c for c in coffee.columns if c != "Date"]

    product = st.selectbox(
        "Choose Coffee",
        products
    )

    coffee = coffee.sort_values("Date")

    fig = px.line(

        coffee,

        x="Date",

        y=product,

        markers=True,

        title=f"{product} Sales"

    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    st.subheader("📈 Weekly Sales Trend")

    weekly = (
        coffee
        .set_index("Date")
        .resample("W")
        .sum()
    )

    fig_week = px.line(
        weekly,
        y=product,
        markers=True,
        title=f"Weekly {product} Sales"
    )

    st.plotly_chart(fig_week, width="stretch")

    st.markdown("---")

    st.subheader("📅 Monthly Sales Trend")

    monthly = (
        coffee
        .set_index("Date")
        .resample("ME")
        .sum()
    )

    fig_month = px.bar(
        monthly,
        y=product,
        title=f"Monthly {product} Sales"
    )

    st.plotly_chart(fig_month, width="stretch")

    st.markdown("---")

    st.subheader("🍩 Coffee Sales Distribution")

    # Total sales of each coffee
    sales = coffee.drop(columns="Date").sum().reset_index()

    sales.columns = ["Coffee", "Sales"]

    fig_pie = px.pie(
        sales,
        names="Coffee",
        values="Sales",
        hole=0.55,
        title="Coffee Sales Distribution"
    )

    fig_pie.update_traces(textposition="inside", textinfo="percent+label")

    st.plotly_chart(fig_pie, width="stretch")

    st.write("Statistics")

    st.dataframe(coffee[[product]].describe())

# --------------------------------------------------
# Croissant Analysis

elif page == "Croissant Analysis":

    st.title("Croissant Sales")

    croissant = croissant.sort_values("Date")

    fig = px.line(

        croissant,

        x="Date",

        y="Number Sold",

        markers=True,

        title="Croissant Sales"

    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(croissant.describe().round(2))

# -----------------------------
# Prediction

elif page == "Prediction":

    st.title("Next 4 Weeks Prediction")

    products = [c for c in prediction.columns if c != "Date"]

    product = st.selectbox(
        "Select Product",
        products
    )

    prediction = prediction.sort_values("Date")

    fig = px.line(

        prediction,

        x="Date",

        y=product,

        markers=True,

        title=f"Predicted {product} Sales"

    )

    st.plotly_chart(fig, width="stretch")

    prediction_display = prediction.copy()
    prediction_display["Date"] = prediction_display["Date"].dt.strftime("%d-%m-%Y")

    st.dataframe(prediction_display)

    st.markdown("---")

    st.download_button(
        label="📥 Download Prediction CSV",
        data=prediction.to_csv(index=False),
        file_name="Predicted_Sales.csv",
        mime="text/csv"
    )

# ----------------------------
# Model Accuracy

elif page == "Model Accuracy":

    st.title("Machine Learning Evaluation")

    st.dataframe(accuracy)

    fig = px.bar(

        accuracy,

        x="Product",

        y="RF_R2",

        color="Product",

        title="Random Forest R² Score"

    )

    st.plotly_chart(fig, width="stretch")

    fig2 = px.bar(

        accuracy,

        x="Product",

        y="LR_R2",

        color="Product",

        title="Linear Regression R² Score"

    )

    st.plotly_chart(fig2, width="stretch")