# OncoVigil — RACE-XGB Breast Tumour Classification

Uncertainty-aware and explainable machine learning research application classifying Wisconsin Diagnostic Breast Cancer (WDBC) morphometry measurements into **Benign**, **Malignant**, or **Uncertain — Refer for Review**.

> **Disclaimer**: Experimental research tool only. This application is not a medical diagnostic device. Results must not be used for clinical decisions.

## Architecture

- **ML Backend (`backend/`)**: Python 3.11 + FastAPI + XGBoost (LRC-Boost custom objective & dual-update callback) + SHAP + Optuna + Mondrian Conformal Prediction + Leaf-Proximity index.
- **Web Server & Proxy (`server.ts`)**: Express server on port `3000` that supervises the FastAPI backend on port `8001`, proxies `/api/*`, and serves the Vite React + TypeScript frontend.
- **Frontend (`src/`)**: React 19, TypeScript, Tailwind CSS v4, Framer Motion (`motion`), Recharts, Plotly.js, and Lucide icons.

## Quick Start

1. Install frontend dependencies:
   ```bash
   npm install
   ```
2. Create Python virtual environment and install ML dependencies (if not already installed):
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install fastapi uvicorn pydantic numpy pandas scipy scikit-learn xgboost shap optuna lightgbm catboost joblib
   ```
3. Train the RACE-XGB model and export evaluation/explainability artifacts:
   ```bash
   npm run train
   ```
4. Start the full-stack application (launches FastAPI + Vite/Express on port 3000):
   ```bash
   npm run dev
   ```
