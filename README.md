# 🍛 Food Waste Prediction & Reduction Advisor

[![CI](https://github.com/digvijay-data/food-waste-advisor/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/food-waste-advisor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/live%20demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](#live-demo)

**Tells a commercial kitchen how much of each dish to cook tomorrow, and shows where its food waste comes from.**

Restaurants, canteens and cloud kitchens in India routinely throw away a fifth of what they cook, yet still run out of popular dishes. This project combines **food-technology domain knowledge** (shelf life, hot-holding limits, food-safety-aware reuse) with **demand forecasting** and **operations research** (the newsvendor model) to fix both problems at once.

> **Result on 4 months of unseen data (4 outlets, 23 dishes):**
> **29 % less food wasted** (5.7 tonnes) · **36 % less food cost wasted** · **same sell-out rate** · **+5.3 % contribution margin** (about ₹7.8 lakh per outlet per year) · **14 t CO₂e avoided**

![Demo: prep plan, what-if, waste insights, policy simulator](docs/demo.gif)

---

## Contents
- [The business problem](#the-business-problem)
- [What it does](#what-it-does)
- [Demo app](#demo-app) · [Live demo](#live-demo)
- [How it works](#how-it-works) · [Architecture](#architecture)
- [Results](#results)
- [Data](#data)
- [Quick start](#quick-start)
- [Using your own data](#using-your-own-data)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)
- [Tech stack](#tech-stack)

## The business problem

Every evening a head chef decides how much of each dish to cook tomorrow, usually by gut feel or "last week plus a buffer". Get it wrong one way and food goes in the bin; get it wrong the other way and customers hear "sorry, biryani khatam ho gaya".

- **Money:** in this 4-outlet business, about **22 % of cooked food is thrown away**: roughly ₹70 lakh of food cost a year.
- **Lost sales:** dishes still **sell out on about 1 in 4 days**, so simply cooking less is not the answer.
- **Food safety:** cooked rice, curries and dairy sweets have short safe holding times, so leftovers can't just be kept.
- **Sustainability:** food waste is a growing ESG and brand issue, and every kg of cooked food wasted is about 2.5 kg CO₂e.

**Who it's for:** restaurant chains, cloud kitchens, corporate and college canteens, hospital cafeterias, caterers and hotel kitchens.

## What it does

| Question a kitchen manager asks | What the advisor gives |
|---|---|
| *How many portions of each dish should we cook tomorrow?* | A prep list per outlet with forecast, likely range, recommended quantity and sell-out risk, downloadable as CSV |
| *What if it rains, it's a holiday, or we run a promotion?* | What-if controls that re-plan instantly |
| *Where is our money going in the bin?* | Waste by dish, category, outlet and weekday, with a Pareto view |
| *What should we actually change in the kitchen?* | Dish-specific, food-safety-aware actions (batch cooking, chilling and FIFO, safe repurposing, food donation) |
| *Would this really save money, or just cause sell-outs?* | A policy simulator that replays past months under different rules |

## Demo app

```bash
streamlit run app/streamlit_app.py
```

| Prep plan | Policy simulator |
|---|---|
| ![Prep plan](docs/screenshots/prep_plan.png) | ![Policy simulator](docs/screenshots/policy_simulator.png) |
| **Waste insights and action plan** | **Model performance** |
| ![Waste insights](docs/screenshots/waste_insights.png) | ![Model performance](docs/screenshots/model_performance.png) |

**What-if planning.** Switch on a promotion, a holiday or heavy rain and the whole prep list re-plans instantly:

![What-if planning](docs/screenshots/what_if.png)

**Dish-level action plan.** Each high-waste dish gets practical, food-safety-aware fixes:

![Action plan](docs/screenshots/action_plan.png)

## Live demo

The app is ready for **Streamlit Community Cloud** (free). The dataset ships with the repo, and the model trains itself on first launch (about 10 seconds), so there is nothing else to upload.

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Repository `digvijay-data/food-waste-advisor`, branch `main`, main file `app/streamlit_app.py`.
3. Under *Advanced settings* choose **Python 3.12**, then **Deploy**.

Once it is live, paste the app URL into the **Live demo** badge at the top of this README.

## How it works

### Architecture

**Data and decision flow**

```mermaid
flowchart LR
    A[POS sales log<br/>+ sold-out times] --> B[Unconstrain demand<br/>on sold-out days]
    W[Weather · Indian festival calendar<br/>· promotions · dish attributes] --> C
    B --> C[Feature engineering<br/>lags, rolling stats, calendar]
    C --> D[Gradient boosting<br/>Poisson loss]
    D --> E[Negative-binomial<br/>uncertainty per category]
    E --> F[Newsvendor rule<br/>cost of too few vs too many]
    F --> G[Prep plan + waste<br/>reduction actions]
```

**Code modules: offline training vs the live app**

```mermaid
flowchart TB
    subgraph Offline["Offline pipeline: scripts/train.py"]
        D1[data.py<br/>sales log generator / loader] --> D2[features.py<br/>leakage-safe features]
        D2 --> D3[model.py<br/>Poisson GBM + NB dispersion]
        D3 --> D4[(models/demand_model.joblib)]
        D3 --> D5[advisor.py<br/>policy simulation]
        D5 --> D6[(reports/metrics.json<br/>reports/figures/*.png)]
    end
    subgraph Online["Streamlit app: app/streamlit_app.py"]
        U[Kitchen manager<br/>picks outlet, date, what-if] --> A1[Prep plan<br/>newsvendor quantities]
        U --> A2[Waste insights<br/>+ action plan]
        U --> A3[Policy simulator]
        U --> A4[Model performance]
    end
    D4 --> A1
    D4 --> A3
    D6 --> A4
    S[simulation.py<br/>FIFO kitchen inventory] -.-> D1
    S -.-> D5
```

### Step by step

**1. Sales are not demand.** When biryani sells out at 2 pm, the POS records fewer sales than customers wanted. Training on raw sales makes the model under-forecast, which causes more sell-outs, which lowers recorded sales further. The pipeline uses the **sold-out time** to estimate the missed demand (on sale for 9 of 14 hours means demand was about sales × 14/9).

**2. Forecast.** A `HistGradientBoostingRegressor` with Poisson loss predicts next-day demand per outlet and dish. It uses weekday, public holidays, festivals and festival eves (Diwali, Holi, Raksha Bandhan and others), Navratri (non-veg demand drops), temperature and rain (chai up when it rains, lime soda up in heat), promotions, dish attributes and lagged demand. Every lag is shifted so the forecast uses only what is known when tomorrow's prep list is written.

**3. Uncertainty.** A negative-binomial dispersion per menu category, fitted on a hold-out window, turns the point forecast into a full distribution. The quantiles are well calibrated: the P80 forecast covers demand on 79.6 % of test days.

**4. Decision.** Cooking the forecast is *not* optimal. One portion too few of chicken biryani loses about ₹165 of margin and goodwill; one too many costs about ₹105 of food, cooking and disposal. The cost-minimising quantity is the demand quantile at the critical ratio **τ = Cu / (Cu + Co)**. Dishes that can be chilled and sold the next day (gulab jamun, rasmalai, dosa batter) get a lower overage cost and so a higher τ. An optional **waste penalty (₹/kg)** lets management buy extra sustainability with a little service level.

**5. Advice.** A rules layer turns each dish's waste profile into actions grounded in food science: short hot-holding life leads to smaller, more frequent batches; cooked rice must be chilled within 2 hours before reuse (*Bacillus cereus* risk); breads should be cooked to order from ready dough; chillable sweets should be labelled and sold FIFO; and safe, untouched surplus can go to FSSAI-registered food-recovery partners (Save Food Share Food).

## Results

Time-based split: **train** Jan 2024 to Jun 2025 · **calibrate** Jul to Aug 2025 · **test** Sep to Dec 2025 (includes Navratri, Diwali and Christmas).

### Forecast accuracy (test period, next-day demand)

| Model | MAE (portions) | RMSE | WAPE | Bias |
|---|---:|---:|---:|---:|
| Naive (same day last week) | 14.09 | 22.90 | 36.7 % | +0.7 % |
| 7-day moving average | 14.12 | 22.86 | 36.8 % | +0.4 % |
| Chef's rule (4-week weekday average) | 11.19 | 18.01 | 29.2 % | +0.4 % |
| **Gradient boosting (this project)** | **9.66** | **15.75** | **25.1 %** | −3.2 % |

<img src="reports/figures/forecast_vs_actual.png" width="49%"> <img src="reports/figures/feature_importance.png" width="49%">

### Business impact: same customers, three production policies

![Policy comparison](reports/figures/policy_comparison.png)

The chef's rule is the kitchen's actual historical decision ("average of the last four same weekdays, plus 25 %"). The AI policies decide each evening with only the information available then.

| 122 test days, 4 outlets | Chef's rule (current) | AI forecast (mean) | **AI + newsvendor** |
|---|---:|---:|---:|
| Food wasted | 19.6 t | 7.4 t | **13.9 t (−29 %)** |
| Food cost wasted | ₹25.0 L | ₹9.6 L | **₹16.0 L (−36 %)** |
| Waste rate | 22.1 % | 10.2 % | **16.8 %** |
| Dish-days sold out | 26.4 % | 46.2 % ❌ | **26.7 %** |
| Contribution margin | ₹195.8 L | ₹199.3 L | **₹206.3 L (+5.3 %)** |
| CO₂e from waste | 49.0 t | 18.6 t | **34.7 t** |

**Cooking exactly the forecast is a trap.** It looks great on waste, but dishes sell out on almost half of days. The newsvendor rule turns a modest accuracy gain into a large business gain.

### What the data says about waste

<img src="reports/figures/waste_by_category.png" width="49%"> <img src="reports/figures/waste_heatmap.png" width="49%">

- **Curries and rice dishes are about 80 % of the money wasted.** They combine high food cost with short shelf life.
- **Chillable items waste about a third as much** (8 to 10 % against 24 %). Shelf life is a lever, not just a constraint.
- **The corporate canteen wastes 34 to 39 % at weekends.** A weekday average cannot adapt to collapsing footfall.
- **Six dishes account for 62 % of waste cost**, so a pilot can start small.

Full analysis: [`notebooks/01_eda_and_modelling.ipynb`](notebooks/01_eda_and_modelling.ipynb).

## Data

Kitchen-level production and waste logs are almost never public, so this project ships a **documented synthetic dataset** ([`data/kitchen_sales.csv.gz`](data/kitchen_sales.csv.gz), 61,404 rows: 4 outlets × 23 dishes × 2 years). A one-week, one-outlet extract is in [`data/sample_kitchen_sales.csv`](data/sample_kitchen_sales.csv) for a quick look in Excel or GitHub's table view. The data is generated by [`src/foodwaste/data.py`](src/foodwaste/data.py) from explicit, realistic assumptions:

- **Outlets with different rhythms:** a Bengaluru corporate canteen (weekday-heavy, near-empty on holidays), a Pune family restaurant (weekend peaks), a Gurugram cloud kitchen (rain *boosts* delivery orders) and a Hyderabad hospital cafeteria (steady).
- **Indian calendar:** 2024 to 2025 public holidays and festivals, festival-eve sweet buying, and Navratri.
- **City weather:** seasonal temperature and monsoon rainfall by city.
- **Dish attributes:** food cost and menu price in ₹, portion weight, and hot-holding shelf life (for example 4 h for cooked rice, 48 h chilled for gulab jamun).
- **Noise:** over-dispersed negative-binomial demand, random promotions and slow business growth.
- **Kitchen behaviour:** the chef's rule of thumb, FIFO carry-over for chillable items, and sold-out timestamps from the POS.

`true_demand` exists only because the data is simulated. It is **never a model feature**. It is used only to score forecasts and to replay every policy against the same customers. Regenerate with `make data` (seeded and deterministic).

| Column group | Columns |
|---|---|
| Keys | `date`, `outlet_id`, `outlet_name`, `outlet_type`, `city`, `item_id`, `item_name`, `category` |
| Context | `temp_c`, `rain_mm`, `is_public_holiday`, `is_festival`, `is_festival_eve`, `is_navratri`, `event_name`, `is_promo` |
| Dish | `is_veg`, `shelf_life_hrs`, `carryover_allowed`, `unit_cost_inr`, `menu_price_inr`, `portion_kg` |
| Operations | `opening_stock`, `prepared_qty`, `sold_qty`, `wasted_qty`, `stockout`, `hours_on_sale`, `demand_est`, `waste_kg`, `waste_cost_inr` |
| Simulation only | `true_demand` |

## Quick start

```bash
git clone https://github.com/digvijay-data/food-waste-advisor.git
cd food-waste-advisor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

make train      # train the model, write reports/metrics.json and figures (about 10 s)
make test       # 25 unit tests
make app        # open http://localhost:8501
```

**What you should see:** `make train` prints the accuracy table and the policy KPIs above, `make test` ends with `25 passed`, and the app opens on tomorrow's prep plan for the Pune restaurant. To refresh the README visuals, run `python scripts/screenshots.py` and `python scripts/demo_gif.py` while the app is running.

No `make`? Run `python scripts/train.py`, `pytest -q` and `streamlit run app/streamlit_app.py` directly. The app trains the model on first launch if `models/` is empty.

## Using your own data

1. Export your POS and production log with the columns in the [Data](#data) table. `true_demand` is not needed. If you don't log sold-out times, set `hours_on_sale = 14` and the model will still work, with some under-forecasting on busy days.
2. Edit `src/foodwaste/config.py` with your menu (cost, price, portion size, shelf life), outlets and holiday calendar.
3. Replace `data/kitchen_sales.csv.gz` and run `python scripts/train.py`.
4. For live use, feed tomorrow's weather forecast (for example from a weather API) into the prep plan, and retrain weekly.

## Project structure

```
food-waste-advisor/
├── app/streamlit_app.py          # interactive dashboard (4 tabs)
├── data/
│   ├── kitchen_sales.csv.gz      # synthetic 2-year sales log (61k rows)
│   └── sample_kitchen_sales.csv  # one-week extract for a quick look
├── docs/                         # demo.gif and app screenshots
├── notebooks/01_eda_and_modelling.ipynb
├── reports/
│   ├── metrics.json              # accuracy, calibration, policy KPIs
│   ├── policy_kpis*.csv
│   └── figures/                  # all charts used in this README
├── scripts/
│   ├── train.py                  # end-to-end pipeline
│   ├── screenshots.py            # regenerates docs/screenshots
│   └── demo_gif.py               # regenerates docs/demo.gif
├── src/foodwaste/
│   ├── config.py                 # menu, outlets, Indian calendar, cost constants
│   ├── data.py                   # synthetic data generator
│   ├── simulation.py             # kitchen inventory mechanics (FIFO, carry-over)
│   ├── features.py               # leakage-safe feature engineering
│   ├── model.py                  # Poisson GBM + negative-binomial uncertainty
│   ├── advisor.py                # newsvendor planning, policy simulation, advice
│   └── plots.py                  # report figures
└── tests/                        # 25 pytest tests (mass balance, leakage, calibration, impact)
```

## Limitations and next steps

- **Synthetic data.** Effect sizes are realistic but assumed. Validate the pipeline on a real kitchen's POS export before quoting savings.
- **Weather is treated as a perfect forecast.** In production, use the next-day forecast, which is slightly less accurate.
- **One decision per day.** Many kitchens cook in batches. An intraday model (re-plan at 1 pm from morning sales) would cut waste further.
- **Next steps:** ingredient-level planning (convert portions to a purchase list), menu engineering (drop chronically wasted low-margin dishes), and a WhatsApp or email daily prep-list bot.

## Tech stack

| Layer | Tools | Used for |
|---|---|---|
| Data | pandas, NumPy | Sales log, feature engineering, simulation |
| Machine learning | scikit-learn (`HistGradientBoostingRegressor`) | Next-day demand forecast with Poisson loss |
| Statistics and OR | SciPy (negative binomial) | Forecast uncertainty and newsvendor optimisation |
| Visualisation | Matplotlib, Altair | Report figures and interactive app charts |
| App | Streamlit | 4-tab dashboard with what-if planning |
| Quality | pytest (25 tests), Ruff, GitHub Actions | Mass balance, leakage, calibration and impact tests on every push |
| Domain | Food technology | Shelf life, hot-holding limits, safe reuse and donation guidance |

## About

Built by **[Digvijay](https://github.com/digvijay-data)**, a food technologist turned data scientist. Available for freelance projects in demand forecasting, food-industry analytics, ML dashboards and data apps.

Licensed under the [MIT License](LICENSE).
