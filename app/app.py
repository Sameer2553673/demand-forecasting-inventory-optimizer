import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Inventory Optimizer", page_icon="📦", layout="wide")


@st.cache_data
def load_data():
    return {
        "comparison": pd.read_csv(DATA / "policy_comparison.csv", index_col=0),
        "frontier": pd.read_csv(DATA / "tradeoff_frontier.csv"),
    }


d = load_data()

st.title("📦 Demand Forecasting & Inventory Optimizer")
st.caption("Walmart M5 data · Store CA_1 · 3,047 products · 8-week simulation")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🧩 Segmentation", "🔍 Product Explorer", "🎛️ What-if Simulator"])

# ---------------- TAB 1: OVERVIEW ----------------
with tab1:
    c = d["comparison"]
    rt = c.loc["Rule of thumb (3 wks cover)"]
    sm = c.loc["Smart (LightGBM + SS)"]

    st.subheader("Smart policy vs rule of thumb")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fill rate", f"{sm['Fill rate']:.1%}",
              f"{(sm['Fill rate'] - rt['Fill rate']) * 100:+.1f} pts")
    k2.metric("Stockout weeks", f"{sm['Stockout weeks']:.1%}",
              f"{sm['Stockout weeks'] / rt['Stockout weeks'] - 1:+.0%}", delta_color="inverse")
    k3.metric("Lost margin (8 wks)", f"${sm['Lost margin ($)']:,.0f}",
              f"{sm['Lost margin ($)'] / rt['Lost margin ($)'] - 1:+.0%}", delta_color="inverse")
    k4.metric("Total cost (8 wks)", f"${sm['Total cost ($)']:,.0f}",
              f"{sm['Total cost ($)'] / rt['Total cost ($)'] - 1:+.0%}", delta_color="inverse")

    st.info("**For the same 96% fill rate, the smart policy needs 41% less inventory** "
            "($77K vs $130K) than a uniform weeks-of-cover rule.")

    fig = px.line(d["frontier"], x="Avg inventory ($)", y="Fill rate", color="Policy",
                  markers=True, text="Setting",
                  title="Inventory investment vs service level")
    fig.update_traces(textposition="top left")
    fig.update_layout(yaxis_tickformat=".1%", xaxis_tickprefix="$", height=450,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**All policies compared (8-week test period)**")
    st.dataframe(c.style.format({
        "Fill rate": "{:.1%}", "Stockout weeks": "{:.1%}", "Avg inventory ($)": "${:,.0f}",
        "Holding cost ($)": "${:,.0f}", "Lost margin ($)": "${:,.0f}", "Total cost ($)": "${:,.0f}"}),
        use_container_width=True)

with tab2:
    st.info("Coming next: ABC-XYZ segmentation")
with tab3:
    st.info("Coming next: product-level forecast and policy")
with tab4:
    st.info("Coming next: interactive what-if simulator")