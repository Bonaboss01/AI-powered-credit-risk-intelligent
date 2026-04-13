# SunnyX AI Credit Risk Intelligence System

A **product-driven data science project** to build a **clean, explainable Credit Risk Analytics MVP** for organisations that issue credit and need better, defensible risk decisions.

The project mirrors how professional data teams operate — with clear roles, reproducible pipelines, and **business-ready, explainable modelling decisions**.

SunnyX AI Credit Risk Intelligence System is an AI-powered decision intelligence platform that predicts borrower risk, supports credit approval decisions, explains model outputs, and enables interactive risk analysis through machine learning and Generative AI.

---

## 🧠 Problem Statement

**We are building an explainable credit risk analytics system for lenders and credit-issuing businesses to help them assess default risk, understand customer behaviour, and support better lending decisions.**

---

## 🎯 Project Goal

The goal of this project is to:

- Prepare customer and transaction data in a **reproducible, auditable** manner  
- Explore and understand behavioural patterns related to credit risk  
- Engineer meaningful features (including **RFM-based behavioural indicators**)  
- Build and evaluate a **baseline, explainable credit risk model**  
- Clearly document **assumptions, limitations, and decision-relevant insights**

This project prioritises **quality, clarity, and decision usefulness** over complexity.

---

## 👤 Target Users

This system is designed for:

- Small to mid-sized lenders  
- Fintechs and micro-lending platforms  
- Credit analysts and risk teams  
- Organisations seeking **transparent, explainable** credit risk insights  

**Not intended for (Phase 1):**
- Fully automated loan approval systems  
- High-frequency real-time credit scoring  
- Large-scale enterprise production environments  

---

## 📦 Scope (Phase 1 – MVP)

### ✅ In scope:
- Data ingestion, cleaning, and validation  
- Exploratory data analysis (EDA)  
- Feature engineering & RFM analysis  
- Baseline credit risk modelling and evaluation  
- Clear documentation and analytical storytelling  

### ❌ Out of scope (Phase 1):
- APIs and deployment  
- Advanced MLOps pipelines  
- Monitoring and drift detection  
- Production cloud infrastructure  

These will be explored in later versions.

---

## 📁 Project Structure

```text
data/
├── raw/
├── processed/
└── external/

notebooks/
├── 01_data_exploration.ipynb
├── 02_feature_engineering.ipynb
├── 03_rfm_analysis.ipynb
└── 04_baseline_credit_model.ipynb

src/
├── data/
│   ├── ingest.py
│   └── validate.py
├── features/
│   ├── build_features.py
│   └── rfm_features.py
└── models/
    ├── train.py
    ├── evaluate.py
    └── predict.py

docs/
└── assumptions.md
