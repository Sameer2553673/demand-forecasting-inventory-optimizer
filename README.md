# Demand Forecasting & Inventory Optimizer

**Turning sales data into store-level inventory decisions: what to stock, how much, and when to reorder.**

**Live demo:** [sameer-inventory-optimizer.streamlit.app](https://sameer-inventory-optimizer.streamlit.app) | Built on Walmart's M5 sales data (store CA_1, 3,049 products, 5 years of daily sales)

![Dashboard overview](assets/overview.png)

---

## Results

Compared with a common rule-of-thumb policy (keep 3 weeks of average sales for every product), over an 8-week simulation of 3,047 products:

| Metric | Rule of thumb | Smart policy | Change |
|---|---|---|---|
| Fill rate | 93.9% | **96.4%** | +2.5 pts |
| Stockout weeks | 11.9% | **6.7%** | **-44%** |
| Lost margin | $16,703 | **$9,133** | **-45%** |
| Total cost (holding + lost margin) | $19,857 | **$12,405** | **-38%** |

**For the same 96% fill rate, the smart policy needs 41% less inventory** ($77K vs $130K).

---

## The Business Problem

Store planners must decide what to reorder for thousands of products every week. Too much stock ties up cash and shelf space; too little loses sales and customers. Many stores apply one rule to every product, which over-stocks stable items and under-protects erratic ones.

## Approach

| Step | What I did | Notebook |
|---|---|---|
| 1. Data preparation | Reshaped 5.9M daily records; added prices, events and SNAP days | `01_data_exploration` |
| 2. Demand analysis | Trends, weekly patterns, seasonality and weekday-adjusted event effects | `02_eda_insights` |
| 3. Segmentation | ABC (value) x XYZ (predictability) classification into 9 segments | `03_abc_xyz_segmentation` |
| 4. Forecasting | Baselines vs LightGBM (Tweedie objective for intermittent demand) | `04_forecasting` |
| 5. Inventory policy | Safety stock, reorder point and EOQ per product, with service levels by segment | `05_inventory_policy` |
| 6. Simulation | Week-by-week replay comparing policies on service and cost | `06_simulation` |
| 7. Dashboard | Interactive Streamlit app with a what-if simulator | `app/` |

## Key Insights

- **Weekends sell 42% more than weekdays**, so replenishment should land on Thursday/Friday.
- **61% of products sell nothing on more than half of days.** Demand is highly intermittent, so one method can't fit all products.
- **Controlling for weekday changed the story:** the Super Bowl's apparent +18% lift disappeared (it always falls on a Sunday); the real outlier is **Labor Day at +33%**.
- **661 stable, high-value products (22%) drive 51% of revenue**, while **511 erratic, low-value products earn just 2.4%**, making them candidates for leaner stocking or delisting.
- **LightGBM reduced forecast error by 6%** vs the best baseline (WAPE 32.6% vs 34.6%), with the biggest gains on hard-to-forecast products.
- **Sales are not the same as demand:** a top product showed two weeks of zero sales, a stockout rather than lost demand, which inflates measured uncertainty and therefore safety stock.

## Dashboard

| Segmentation | Product Explorer |
|---|---|
| ![Segmentation](assets/segmentation.png) | ![Product Explorer](assets/product_explorer.png) |

**What-if simulator:** set service levels by ABC class and re-run the 8-week simulation live.

![What-if simulator](assets/whatif.png)

## Assumptions

Lead time 1 week | weekly review | unit cost = 70% of price | holding cost 25% per year | ordering cost $5 per order line | service level A 98%, B 95%, C 90%.

## Limitations and Next Steps

- **Single store, 8-week test:** extend to all 10 stores and a longer back-test.
- **Recorded sales understate true demand during stockouts:** detect and correct stockout periods before estimating uncertainty.
- **Uncertainty estimated from 8 validation weeks:** use a longer rolling window.
- **Fixed lead time:** model supplier lead-time variability.

## Tech Stack

Python | pandas | NumPy | LightGBM | SciPy | Plotly | Streamlit

## Run Locally

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/Sameer2553673/demand-forecasting-inventory-optimizer.git
   cd demand-forecasting-inventory-optimizer
   pip install -r requirements.txt
   ```
2. **Dashboard only:** the app runs on the small files already in `app/data/`:
   ```bash
   streamlit run app/app.py
   ```
3. **Full analysis:** download `calendar.csv`, `sell_prices.csv` and `sales_train_evaluation.csv` from [Kaggle M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) into `data/raw/`, then run the notebooks in order.

## Project Structure

```
app/                 Streamlit dashboard
  app.py
  simulation.py      inventory simulation engine
  data/              compact data for the app
notebooks/           analysis, 01 to 07
assets/              screenshots
data/                raw and processed data (not tracked)
requirements.txt
```

---

**Sameer Khan N** | MBA, VGSoM, IIT Kharagpur | Ex-Software Engineer
[LinkedIn](https://www.linkedin.com/in/sameer-khan-34313423b) | [GitHub](https://github.com/Sameer2553673)