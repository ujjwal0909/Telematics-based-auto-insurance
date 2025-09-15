# 📘 Telematics Insurance Prediction Dashboard

An interactive analytics dashboard built with **Streamlit** to predict driver risk, assess premiums, and visualize telematics data.  
The system supports both **trained models (`.pkl`)** and **external API data sources**.  

---

## 🚀 Features
- Load and use pre-trained ML models:
  - `risk_model_random_forest_new.pkl`
  - `risk_model_xgboost_new.pkl`
  - `risk_model_neural_network_new.pkl`
  - `scaler_standard_new.pkl`
  - `features_names.pkl`
  - `label_encoder_y.pkl`
- Predict **driver risk categories** (Low / Medium / High).  
- Rich **interactive dashboard** with KPIs, charts, and driver comparisons.  
- Support for **external APIs** (e.g., [Dallas Open Data](https://www.dallasopendata.com)).  

---

## 🛠️ Setup

### 1. Clone Repository
```bash
cd C:\Users\ADMIN\Desktop
git clone <your-repo-url> insurity-main
cd insurity-main
```

### 2. Create Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate    # On Windows PowerShell
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

If `requirements.txt` is missing, generate it with:
```bash
pip install streamlit plotly pandas scikit-learn xgboost joblib requests
pip freeze > requirements.txt
```

---

## ▶️ Running the App

Launch Streamlit:
```bash
streamlit run app.py
```

By default, visit 👉 [http://localhost:8501](http://localhost:8501)

---

## 📂 Project Structure

```
insurity-main/
│
├── app.py                       # Streamlit dashboard
├── train_new_models.py          # Script to train/update models
├── Models/                      # Folder for saved models
│   ├── risk_model_random_forest_new.pkl
│   ├── risk_model_xgboost_new.pkl
│   ├── risk_model_neural_network_new.pkl
│   ├── scaler_standard_new.pkl
│   ├── features_names.pkl
│   ├── label_encoder_y.pkl
│
├── requirements.txt
└── README.md
```

---

## 🔑 API Integration

1. Add your API key in `.streamlit/secrets.toml` (recommended) or directly in `app.py`.  
   Example:
   ```toml
   [api]
   dallas_key = "your_api_key_here"
   ```
2. The app merges API-driven features with model predictions for richer analysis.  

---

## ✅ Evaluation

### 1. Model Evaluation
Run training script and generate reports:
```bash
python train_new_models.py
```
Outputs classification reports and updates models inside `Models/`.

### 2. Dashboard Evaluation
The Streamlit app provides:
- **Risk score predictions**
- **Premium adjustments**
- **Driving behavior KPIs** (speed, braking, phone use, etc.)
- **Peer comparison & trend analysis**

### 3. Manual Testing
- Upload a **CSV file** of driver trip data, or  
- Enter inputs via dashboard widgets.  

---

## 📌 Notes
- Ensure `.pkl` models match the **features listed in `features_names.pkl`**.  
- If retraining, re-run `train_new_models.py` before launching the dashboard.  
- For deployment, you can use **Streamlit Cloud**, **Heroku**, or Docker.  

---

✨ Built with **Streamlit**, **scikit-learn**, **XGBoost**, and **Plotly**.  
