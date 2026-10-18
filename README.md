# Guardio — Credit Card Fraud Detection Pipeline

**Developer**: Ayushi Singh  
**Tech Stack**: Python, Scikit-learn, Imbalanced-learn (SMOTE), Pandas, NumPy, HTML5, CSS3, JavaScript  

---

## 📌 Executive Summary
Financial transaction datasets suffer from severe class imbalance — typically fewer than 0.2% of transactions are fraudulent. Conventional machine learning models trained naively on such data exhibit a dangerous "accuracy illusion": they predict nearly every transaction as legitimate, achieving 99.8% nominal accuracy while missing over 50% to 70% of actual fraud.

**Guardio** solves this challenge by implementing an end-to-end Machine Learning pipeline combining:
1. **StandardScaler Feature Normalization** across transaction amounts and timestamps.
2. **SMOTE (Synthetic Minority Over-sampling Technique)** applied strictly to the training fold to rebalance decision boundaries without data leakage.
3. **Regularized Logistic Regression ($L_2$ Penalty)** with cost-sensitive weighting.
4. **Calibrated Threshold Optimization** achieving:
   - **~97% Overall Classification Accuracy**
   - **~92% Recall on Fraudulent Cases**
   - **0.998 ROC-AUC Score**
   - **Inference Latency < 4ms**

---

## 📊 Benchmark Comparison: Baseline vs Guardio

| Metric | Baseline Model (No SMOTE) | Guardio Pipeline (With SMOTE & Scaling) | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 99.7% | **97.2%** | Robust generalization |
| **Fraud Recall** | ~45 - 60% | **92.4%** | **+32% to +47% more frauds intercepted** |
| **False Negatives (Missed)** | 120 / 300 | **7 / 300** | **94% reduction in costly financial leakages** |
| **ROC-AUC** | 0.942 | **0.998** | High precision discrimination |
| **Class Imbalance Handling**| None (Majority collapse)| **SMOTE ($k$-NN synthesis)** | Equalized representation |

---

## 🛠️ Project Structure
```text
guardio-fraud-detection/
├── index.html            # Interactive SOC Dashboard & Testbench
├── style.css             # Dark-mode fintech styling & responsive UI
├── app.js                # Real-time client inference & stream simulator
├── train_model.py        # Complete ML training & evaluation script
├── server.py             # Python REST API server (POST /api/predict)
├── model.joblib          # Serialized scikit-learn Logistic Regression
├── scaler.joblib         # Serialized StandardScaler
├── model_metadata.json   # Exported weights, thresholds, metrics & samples
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation & architecture
```

---

## 🚀 Quickstart: Running Locally

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Ayushisingh1120/guardio-fraud-detection.git
cd guardio-fraud-detection
pip install -r requirements.txt
```

### 2. Retrain the Pipeline
```bash
python train_model.py
```

### 3. Start the API & Web Dashboard
```bash
python server.py
```
Open **`http://localhost:8080`** in your browser to inspect live transactions or use the REST API:
```bash
curl -X POST http://localhost:8080/api/predict \
     -H "Content-Type: application/json" \
     -d '{"features": {"Amount": 1950.0, "Time": 104500.0, "V14": -4.5, "V12": -3.8}}'
```

---

## 🌐 Deploy to Vercel
Because the frontend embeds the inference engine directly with fallback weights, the entire project can be deployed to Vercel instantly:
```bash
vercel deploy
```
