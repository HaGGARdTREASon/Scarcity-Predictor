🌾 OmniCommodity AI & OSINT Scarcity Predictor

Real-time agricultural commodity & energy scarcity forecasting driven by PyTorch neural attention fusion and automated OSINT threat intelligence.

🌐 Live Demo

Experience the live web command center and real-time inference engine hosted on Hugging Face Spaces:

👉 Launch Live Demo on Hugging Face Spaces

⚡ Overview

OmniCommodity AI is a hybrid Machine Learning & Open-Source Intelligence (OSINT) engine designed to predict commodity prices and scarcity risks across Indian state mandis. By fusing real-time agricultural market data, live weather metrics, energy market trends, and automated RSS security threat feeds, it provides multi-variable scarcity forecasting via a resilient FastAPI server.

🛠️ Key Features

Zero-Dependency Native HTML Parser: Uses a custom HTML parser built on Python's core html.parser library, completely bypassing fragile third-party engines like html5lib or lxml for 100% crash-free execution on Hugging Face Spaces and headless servers.

OSINT Security & Disaster Ingestion: Real-time RSS threat scoring analyzing national unrest, military alerts, severe weather warnings (cyclones, heatwaves, frost), and global energy crises.

Deep Neural Network Fusion (OmniCommodityNet): Dual-input PyTorch architecture combining TF-IDF text embeddings (DNN) with quantitative telemetry (1D-Conv + Dense) through a trainable attention layer.

Energy & Fuel Trackers: Live price tracking and scarcity projections for Petrol, Diesel, CNG, LPG, and Coal.

Embedded Web Command Center: Built-in web terminal at the root route (/) rendering live standard output logs directly inside an interactive browser UI.

🏗️ System Architecture

                      ┌──────────────────────────┐
                      │  OSINT Feeds & Scraping  │
                      │  (Open-Meteo, RSS, Web)  │
                      └─────────────┬────────────┘
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼                                               ▼
┌───────────────────────┐                       ┌───────────────────────┐
│   Text Tokenizer      │                       │ Telemetry Feature     │
│   (TF-IDF Vectorizer) │                       │ Scaler (Prices/Dates) │
└───────────┬───────────┘                       └───────────┬───────────┘
            │                                               │
            ▼                                               ▼
┌───────────────────────┐                       ┌───────────────────────┐
│  Text DNN Sub-Network │                       │ 1D-Conv Telemetry     │
└───────────┬───────────┘                       └───────────┬───────────┘
            │                                               │
            └───────────────────────┬───────────────────────┘
                                    ▼
                        ┌───────────────────────┐
                        │   Attention Layer     │
                        └───────────┬───────────┘
                                    ▼
                        ┌───────────────────────┐
                        │     Fusion Layer      │
                        └───────────┬───────────┘
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼                                               ▼
┌───────────────────────┐                       ┌───────────────────────┐
│   Price Multiplier    │                       │   Scarcity Risk (%)   │
│         Head          │                       │         Head          │
└───────────────────────┘                       └───────────────────────┘


🧰 Tech Stack

Category

Tools / Libraries

Deployment

Hugging Face Spaces

Framework & API

FastAPI, Uvicorn, Python 3.10+

Deep Learning

PyTorch (torch.nn, torch.fft/Conv1d)

Data Processing

Pandas, NumPy, Scikit-Learn

Web Scraping

Cloudscraper, Requests, html.parser (Standard Library)

🚀 Local Installation & Setup

If you wish to clone and run the application locally on your machine:

1. Clone the Repository

git clone https://github.com/your-username/omnicommodity-ai.git
cd omnicommodity-ai


2. Install Dependencies

pip install torch pandas numpy scikit-learn cloudscraper fastapi uvicorn requests


3. Verify Model Artifacts

Ensure the following pre-trained weight files are placed in the root directory:

omni_scaler.pkl – Scikit-learn Feature Scaler

omni_tfidf.pkl – Scikit-learn TF-IDF Vectorizer

omni_commodity_master.pth – PyTorch Model State Dict

4. Launch the Application

python main.py


Access the local interface at http://127.0.0.1:7860.

📡 API Reference

1. Web Terminal Interface

Endpoint: GET /

Query Parameters:

state (string, default: "West Bengal"): Indian state to evaluate.

days (integer, default: 30): Forecast horizon in days.

Description: Renders a web terminal displaying real-time execution logs, OSINT weather alerts, and predicted price/scarcity tables.

2. REST Scarcity Analysis

Endpoint: GET /analyze

Query Parameters: state (required), days (optional, default: 30)

Example Output:

{
  "status": "success",
  "state": "West Bengal",
  "target_days": 30,
  "intelligence": {
    "weather": "Conditions in West Bengal are relatively stable at 28.5°C.",
    "national_disasters": "NO DIRE WEATHER EVENTS DETECTED.",
    "national_threats": "NATIONWIDE STABILITY: No significant unrest detected."
  },
  "predictions": [
    {
      "Item": "Rice",
      "City": "Kolkata",
      "Today_P": "₹38.50",
      "Fut_P": "₹41.20",
      "Trend": "📈 WILL RISE",
      "Fut_Risk": "⚠️ 54.2% ELEVATED RISK"
    }
  ]
}


3. Direct Mandi Scrape

Endpoint: GET /scrape

Query Parameters: state (required), commodity (optional)

Description: Direct API access to raw, scraped mandi market pricing.

🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

📜 License

Distributed under the MIT License. See LICENSE for details.
