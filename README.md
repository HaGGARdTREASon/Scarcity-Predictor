🌾 OmniCommodity AI & OSINT Scarcity Predictor

Real-time agricultural commodity & energy scarcity forecasting driven by PyTorch neural attention fusion and automated OSINT threat intelligence.

🌐 Live Demo & Hosted Instance

Experience the live web command center and real-time inference engine hosted directly on Hugging Face Spaces:

👉 Launch Live Demo on Hugging Face Spaces

⚡ System Overview

OmniCommodity AI is a cutting-edge hybrid Machine Learning & Open-Source Intelligence (OSINT) engine engineered to forecast commodity prices and scarcity risks across Indian state mandis.

By dynamically fusing real-time agricultural market data, live regional weather telemetry, energy market trends, and automated RSS security threat feeds, it provides multi-variable, real-time scarcity predictions through a high-performance FastAPI server.

🛠️ Key Architectural Features

Zero-Dependency Native HTML Parser: Built on Python's core html.parser library, completely bypassing fragile third-party engines like html5lib or lxml to guarantee 100% crash-free execution on Hugging Face Spaces and headless Linux servers.

Real-time OSINT Security & Disaster Ingestion: Automated RSS feeds analyze national civil unrest, military alerts, severe weather events (cyclones, heatwaves, frost), and global energy crises to compute dynamic threat scores.

Deep Neural Network Fusion (OmniCommodityNet): Dual-input PyTorch architecture combining TF-IDF text embeddings (DNN) with quantitative market telemetry (1D-Conv + Dense) through a trainable attention fusion layer.

Energy & Fuel Trackers: Live automated price tracking and scarcity projections for Petrol, Diesel, CNG, LPG, and Coal.

Embedded Web Command Center: Built-in web terminal at the root route (/) rendering live execution logs, OSINT weather alerts, and formatted market output directly inside an interactive browser interface.

🏗️ Model Architecture Flow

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


🧰 Technology Stack

Category

Component / Library

Hosted Platform

Hugging Face Spaces

API Framework

FastAPI, Uvicorn, Python 3.10+

Deep Learning Engine

PyTorch (torch.nn, torch.fft/Conv1d)

Data Processing & ML

Pandas, NumPy, Scikit-Learn

Web Scraping & Parsers

Cloudscraper, Requests, html.parser (Standard Library)

🚀 Local Installation & Setup

Follow these steps to setup and execute the project locally on your system:

1. Clone the Repository

git clone https://github.com/your-username/omnicommodity-ai.git
cd omnicommodity-ai


2. Install Dependencies

pip install torch pandas numpy scikit-learn cloudscraper fastapi uvicorn requests


3. Verify Model Artifacts

Ensure the following pre-trained binaries are present in the project root directory:

omni_scaler.pkl – Scikit-learn Feature Scaler

omni_tfidf.pkl – Scikit-learn TF-IDF Vectorizer

omni_commodity_master.pth – PyTorch Model State Dict

4. Launch the Application

python main.py


Access the interactive local web dashboard at http://127.0.0.1:7860.

📡 API Reference & Endpoints

1. Interactive Web Command Center

Endpoint: GET /

Query Parameters:

state (string, default: "West Bengal"): Indian state to analyze.

days (integer, default: 30): Forecast horizon in days.

Description: Renders a web terminal displaying real-time system execution logs, OSINT alerts, and predicted commodity scarcity tables.

2. REST Scarcity Analysis Endpoint

Endpoint: GET /analyze

Query Parameters: state (required), days (optional, default: 30)

Sample Response:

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


3. Live Direct Mandi Scraper

Endpoint: GET /scrape

Query Parameters: state (required), commodity (optional)

Description: Provides direct API access to raw scraped mandi market pricing using the zero-dependency standard parser.

🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check out the project issues page.

📜 License

Distributed under the MIT License. See LICENSE for details.
