# 🛒 What-If Sales Simulator

An interactive machine learning web application that predicts retail sales and lets you explore real-time "what-if" business scenarios — built with XGBoost, Streamlit, and Docker, deployed on Hugging Face Spaces.

---

## 🌐 Live Demo
👉 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME)

---

## 📌 Overview

Most ML projects just train a model and stop there. This project goes further — it turns a trained sales prediction model into an **interactive decision-making tool** that lets anyone experiment with business scenarios and instantly see the impact on predicted sales.

> "What if I increase the discount to 40%?"
> "What if I switch from Standard shipping to Same Day?"
> "What if I sell Technology products in the West region?"

Change any input — get an instant answer.

---

## 🎯 Features

- 🔮 **Real-time sales prediction** — updates instantly as you change inputs
- 📈 **2D What-If Chart** — vary one parameter and see how sales responds across its full range
- 🧊 **3D Surface Chart** — visualise how two parameters interact together to affect sales
- 🎚️ **Interactive sliders and dropdowns** — for all key business variables
- 📊 **Model metrics displayed** — MAE and R² shown transparently on the UI

---

## 🗃️ Dataset

**Superstore Sales Dataset** — a real US retail dataset containing ~10,000 orders with the following columns:

| Column | Description |
|--------|-------------|
| Ship Mode | Delivery speed (Same Day, First Class, Second Class, Standard) |
| Segment | Customer type (Consumer, Corporate, Home Office) |
| State / Region | US location of the order |
| Category / Sub-Category | Product type (Furniture, Technology, Office Supplies) |
| Sales | Target variable — total order sales value ($) |
| Quantity | Number of units ordered |
| Discount | Discount applied (0.0 to 0.8) |
| Profit | Profit made on the order ($) |

---

## 🧠 How It Works

```
Raw CSV Data
     │
     ▼
Data Preprocessing
  • Drop irrelevant columns (IDs, names, etc.)
  • Engineer "Shipping Days" from Order Date & Ship Date
  • Label encode all categorical columns
  • Train/test split (80/20)
  • Standard scaling
     │
     ▼
XGBoost Regressor
  • 200 estimators, learning rate 0.05
  • Tree method: hist (fast CPU training)
  • Trained on 80% of data
  • Evaluated on unseen 20%
     │
     ▼
Save as .pkl files
  (model, scaler, encoders, feature_cols, metrics)
     │
     ▼
Streamlit App
  • Loads .pkl files instantly (no retraining)
  • Encodes + scales user inputs identically to training
  • Returns predicted Sales in real time
  • Renders 2D and 3D What-If charts
```

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | XGBoost Regressor |
| MAE | $129.31 |
| R² Score | 0.7188 |

The model explains **71.88%** of sales variation with an average prediction error of **$129** — solid performance for real-world retail data where many external factors (seasonality, marketing, competitor pricing) are not captured in the dataset.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Model | XGBoost |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualization | Matplotlib (2D + 3D) |
| Web UI | Streamlit |
| Containerization | Docker |
| Deployment | Hugging Face Spaces |

---

## 📁 Project Structure

```
├── app.py                ← Streamlit UI + prediction + charts
├── train.py              ← Data preprocessing + model training (run locally)
├── Dockerfile            ← Docker container setup
├── README.md             ← This file
├── model.pkl             ← Trained XGBoost model
├── scaler.pkl            ← Fitted StandardScaler
├── encoders.pkl          ← Fitted LabelEncoders for categorical columns
├── feature_cols.pkl      ← Ordered list of feature column names
└── metrics.pkl           ← MAE and R² scores
```

---

## 🚀 Run Locally

### Step 1 — Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/what-if-sales-simulator.git
cd what-if-sales-simulator
```

### Step 2 — Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib streamlit
```

### Step 3 — Add the dataset
Download the Superstore dataset from [Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) and place it as `superstore.csv` in the project folder.

### Step 4 — Train the model
```bash
python train.py
```
This generates the 5 `.pkl` files.

### Step 5 — Run the app
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🐳 Run with Docker

```bash
docker build -t what-if-simulator .
docker run -p 8501:8501 what-if-simulator
```

---

## 💡 Business Insights This Tool Reveals

- 📉 **Heavy discounts reduce profitability** without always increasing sales
- 🏆 **Technology category** consistently predicts higher sales than Furniture or Office Supplies
- 🚀 **Same Day shipping** correlates with higher-value orders
- 🗺️ **West and East regions** outperform Central and South on average
- ⚖️ **Near-zero profit orders** are both low-sales AND low-margin — the worst combination

---

## 🤝 Contributing

Pull requests are welcome! If you'd like to improve the model accuracy, add new features, or enhance the UI, feel free to fork and submit a PR.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

Built by **[Your Name]**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/YOUR_PROFILE)

---

⭐ If you found this project useful, please give it a star on GitHub!
