import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import norm
from pathlib import Path

DATA = Path(__file__).parent / "data"
PROTECTION_WEEKS = 2   # review period (1 wk) + lead time (1 wk)
LEAD_TIME = 1

st.set_page_config(page_title="Inventory Optimizer", page_icon="📦", layout="wide")


@st.cache_data
def load_data():
    return {
        "comparison": pd.read_csv(DATA / "policy_comparison.csv", index_col=0),
        "frontier": pd.read_csv(DATA / "tradeoff_frontier.csv"),
        "segments": pd.read_parquet(DATA / "abc_xyz_segments.parquet"),
        "policy": pd.read_parquet(DATA / "inventory_policy.parquet"),
        "test": pd.read_parquet(DATA / "test_forecasts.parquet"),
        "history": pd.read_parquet(DATA / "weekly_history.parquet"),
    }


d = load_data()

st.title("📦 Demand Forecasting & Inventory Optimizer")
st.caption("Walmart M5 data · Store CA_1 · 3,047 products · 8-week simulation")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🧩 Segmentation", "🔍 Product Explorer", "🎛️ What-if Simulator"])

# ======================= TAB 1: OVERVIEW =======================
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
                  markers=True, text="Setting", title="Inventory investment vs service level")
    fig.update_traces(textposition="top left")
    fig.update_layout(yaxis_tickformat=".1%", xaxis_tickprefix="$", height=450,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**All policies compared (8-week test period)**")
    st.dataframe(c.style.format({
        "Fill rate": "{:.1%}", "Stockout weeks": "{:.1%}", "Avg inventory ($)": "${:,.0f}",
        "Holding cost ($)": "${:,.0f}", "Lost margin ($)": "${:,.0f}", "Total cost ($)": "${:,.0f}"}),
        use_container_width=True)

# ======================= TAB 2: SEGMENTATION =======================
with tab2:
    seg = d["segments"]
    st.subheader("ABC-XYZ segmentation")
    st.caption("ABC = share of revenue (A: top 80%, B: next 15%, C: last 5%) · "
               "XYZ = demand variability (X: stable, Y: variable, Z: erratic)")

    all_cats = sorted(seg["cat_id"].unique())
    cats = st.multiselect("Filter by category", all_cats, default=all_cats)
    s = seg[seg["cat_id"].isin(cats)]

    if s.empty:
        st.warning("Select at least one category.")
    else:
        counts = (pd.crosstab(s["ABC"], s["XYZ"])
                    .reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0))
        rev = (pd.crosstab(s["ABC"], s["XYZ"], values=s["revenue"], aggfunc="sum", normalize="all")
                 .reindex(index=list("ABC"), columns=list("XYZ")).fillna(0) * 100).round(1)

        col1, col2 = st.columns(2)
        col1.plotly_chart(px.imshow(counts, text_auto=True, color_continuous_scale="Blues",
                                    title="Number of products"), use_container_width=True)
        col2.plotly_chart(px.imshow(rev, text_auto=True, color_continuous_scale="Greens",
                                    title="Share of revenue (%)"), use_container_width=True)

        summary = s.groupby("segment").agg(products=("item_id", "count"),
                                           revenue=("revenue", "sum"),
                                           strategy=("strategy", "first"))
        summary["% of products"] = summary["products"] / summary["products"].sum()
        summary["% of revenue"] = summary["revenue"] / summary["revenue"].sum()
        st.markdown("**Recommended inventory strategy by segment**")
        st.dataframe(summary[["products", "% of products", "% of revenue", "strategy"]]
                     .style.format({"% of products": "{:.0%}", "% of revenue": "{:.1%}"}),
                     use_container_width=True)

# ======================= TAB 3: PRODUCT EXPLORER =======================
with tab3:
    pol = d["policy"].merge(d["segments"][["item_id", "revenue"]], on="item_id", how="left")
    st.subheader("Product-level forecast and inventory policy")

    f1, f2, f3 = st.columns(3)
    cat = f1.selectbox("Category", ["All"] + sorted(pol["cat_id"].unique()))
    sg = f2.selectbox("Segment", ["All"] + sorted(pol["segment"].unique()))

    options = pol.copy()
    if cat != "All":
        options = options[options["cat_id"] == cat]
    if sg != "All":
        options = options[options["segment"] == sg]
    options = options.sort_values("revenue", ascending=False)

    if options.empty:
        st.warning("No products match these filters.")
    else:
        item = f3.selectbox(f"Product ({len(options):,} matching, sorted by revenue)", options["item_id"])
        r = pol.set_index("item_id").loc[item]

        sl = st.slider("Target service level (%)", 80.0, 99.5,
                       float(r["service_level"] * 100), 0.5,
                       help="Higher service level = fewer stockouts, but more safety stock.")
        z = norm.ppf(sl / 100)
        ss = z * r["sigma_week"] * np.sqrt(PROTECTION_WEEKS)
        rop = r["mean_weekly"] * LEAD_TIME + ss
        cover = ss / r["mean_weekly"] if r["mean_weekly"] > 0 else np.nan

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Segment", r["segment"])
        m2.metric("Avg demand", f"{r['mean_weekly']:.0f} /wk")
        m3.metric("Safety stock", f"{ss:.0f} units", f"{cover:.1f} wks cover", delta_color="off")
        m4.metric("Reorder point", f"{rop:.0f} units")
        m5.metric("Order quantity", f"{r['order_qty']:.0f} units")

        st.success(f"**Instruction:** when stock of **{item}** falls to **{rop:.0f} units**, "
                   f"order **{r['order_qty']:.0f} units**. Safety stock of {ss:.0f} units "
                   f"ties up **${ss * r['unit_cost']:,.0f}** at a {sl:.1f}% service level.")

        hist = d["history"][d["history"]["item_id"] == item][["week_start", "sales"]]
        fc = d["test"][d["test"]["item_id"] == item][["week_start", "ma_4", "lightgbm"]]
        plot_df = hist.merge(fc, on="week_start", how="left").rename(
            columns={"sales": "Actual", "ma_4": "4-week MA", "lightgbm": "LightGBM"})

        fig = px.line(plot_df, x="week_start", y=["Actual", "4-week MA", "LightGBM"], markers=True,
                      title=f"{item}: weekly sales and forecasts",
                      labels={"value": "Units/week", "week_start": "", "variable": ""})
        if not fc.empty:
            fig.add_vrect(x0=fc["week_start"].min(), x1=fc["week_start"].max(),
                          fillcolor="grey", opacity=0.15, line_width=0,
                          annotation_text="Test period", annotation_position="top left")
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

        st.caption(f"Forecast uncertainty (σ): {r['sigma_week']:.1f} units/week · "
                   f"Unit cost: ${r['unit_cost']:.2f} · Lead time: {LEAD_TIME} week · Weekly review")

# ======================= TAB 4: WHAT-IF SIMULATOR =======================
with tab4:
    st.info("Coming next: interactive what-if simulator")