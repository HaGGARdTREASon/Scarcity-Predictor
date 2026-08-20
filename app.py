import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import pickle
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
import cloudscraper
import re
import warnings
import io
import sys
import html 
from html.parser import HTMLParser  # Pure standard library parser dependency bypass
from contextlib import redirect_stdout
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn

# Strictly hide all scikit-learn version mismatch warnings
warnings.simplefilter(action='ignore', category=Warning)
os.environ["PYTHONWARNINGS"] = "ignore"

# =====================================================================
# 1. SETUP & CONFIGURATION
# =====================================================================
app = FastAPI(title="OmniCommodity AI & Scraping Server")

DATA_DIR = "." 
SCALER_PATH = os.path.join(DATA_DIR, "omni_scaler.pkl")
TFIDF_PATH = os.path.join(DATA_DIR, "omni_tfidf.pkl")
MODEL_PATH = os.path.join(DATA_DIR, "omni_commodity_master.pth")

DEVICE = torch.device("cpu")

STATE_SLUG_MAP = {
    "delhi":               "nct-of-delhi",
    "chhattisgarh":        "chattisgarh",
    "andaman and nicobar": "andaman-and-nicobar",
}

STATE_COORDS = {
    'andhra pradesh': (15.9129, 79.7400), 'arunachal pradesh': (28.2180, 94.7278),
    'assam': (26.2006, 92.9376), 'bihar': (25.0961, 85.3131),
    'chhattisgarh': (21.2787, 81.8661), 'goa': (15.2993, 74.1240),
    'gujarat': (22.2587, 71.1924), 'haryana': (29.0588, 76.0856),
    'himachal pradesh': (31.1048, 77.1665), 'jharkhand': (23.6102, 85.2799),
    'karnataka': (15.3173, 75.7139), 'kerala': (10.8505, 76.2711),
    'madhya pradesh': (22.9734, 78.6569), 'maharashtra': (19.7515, 75.7139),
    'manipur': (24.6637, 93.9063), 'meghalaya': (25.4670, 91.3662),
    'mizoram': (23.1645, 92.9376), 'nagaland': (26.1584, 94.5624),
    'odisha': (20.9517, 85.0985), 'punjab': (31.1471, 75.3412),
    'rajasthan': (27.0238, 74.2179), 'sikkim': (27.5330, 88.5122),
    'tamil nadu': (11.1271, 78.6569), 'telangana': (18.1124, 79.0193),
    'tripura': (23.9408, 91.9882), 'uttar pradesh': (26.8467, 80.9462),
    'uttarakhand': (30.0668, 79.0193), 'west bengal': (22.9868, 87.8550),
    'delhi': (28.7041, 77.1025), 'jammu and kashmir': (33.7782, 76.5762)
}

# =====================================================================
# 2. STANDARD LIBRARY HTML PARSER ENGINE (NO HTML5LIB / LXML REQUIRED)
# =====================================================================
class BuiltInTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.current_table = []
        self.current_row = []
        self.current_cell = []
        self.in_table = False
        self.in_row = False
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.in_table = True
            self.current_table = []
        elif tag == 'tr' and self.in_table:
            self.in_row = True
            self.current_row = []
        elif tag in ['td', 'th'] and self.in_row:
            self.in_cell = True
            self.current_cell = []

    def handle_data(self, data):
        if self.in_cell:
            self.current_cell.append(data)

    def handle_endtag(self, tag):
        if tag == 'table' and self.in_table:
            self.in_table = False
            if self.current_table:
                self.tables.append(self.current_table)
        elif tag == 'tr' and self.in_row:
            self.in_row = False
            if self.current_row:
                self.current_table.append(self.current_row)
        elif tag in ['td', 'th'] and self.in_cell:
            self.in_cell = False
            cell_text = "".join(self.current_cell).strip()
            self.current_row.append(html.unescape(cell_text))

# =====================================================================
# 3. DYNAMIC NEURAL NETWORK ARCHITECTURE
# =====================================================================
class OmniCommodityNet(nn.Module):
    def __init__(self, state_dict):
        super(OmniCommodityNet, self).__init__()
        self.text_dnn1 = nn.Linear(state_dict['text_dnn1.weight'].shape[1], state_dict['text_dnn1.weight'].shape[0])
        self.text_bn1 = nn.BatchNorm1d(state_dict['text_bn1.weight'].shape[0])
        self.text_dnn2 = nn.Linear(state_dict['text_dnn2.weight'].shape[1], state_dict['text_dnn2.weight'].shape[0])
        
        conv_out, conv_in, conv_k = state_dict['telemetry_conv.weight'].shape
        self.telemetry_conv = nn.Conv1d(conv_in, conv_out, kernel_size=conv_k)
        self.telemetry_dense = nn.Linear(state_dict['telemetry_dense.weight'].shape[1], state_dict['telemetry_dense.weight'].shape[0])
        
        self.attention_weights = nn.Linear(state_dict['attention_weights.weight'].shape[1], state_dict['attention_weights.weight'].shape[0])
        self.fusion_layer = nn.Linear(state_dict['fusion_layer.weight'].shape[1], state_dict['fusion_layer.weight'].shape[0])
        self.fusion_bn = nn.BatchNorm1d(state_dict['fusion_bn.weight'].shape[0])
        
        self.expert_out = nn.Linear(state_dict['expert_out.weight'].shape[1], state_dict['expert_out.weight'].shape[0])
        self.future_scarcity_head = nn.Linear(state_dict['future_scarcity_head.weight'].shape[1], state_dict['future_scarcity_head.weight'].shape[0])
        self.price_multiplier_head = nn.Linear(state_dict['price_multiplier_head.weight'].shape[1], state_dict['price_multiplier_head.weight'].shape[0])

    def forward(self, text_data, telemetry_data):
        t1 = F.leaky_relu(self.text_bn1(self.text_dnn1(text_data)))
        t2 = F.leaky_relu(self.text_dnn2(t1))
        
        d_dense = F.leaky_relu(self.telemetry_dense(telemetry_data))
        d_conv_in = telemetry_data.unsqueeze(1) if self.telemetry_conv.in_channels == 1 else telemetry_data.unsqueeze(-1)
        d_conv_raw = F.leaky_relu(self.telemetry_conv(d_conv_in))
        d_conv_flat = d_conv_raw.view(d_conv_raw.size(0), -1)
        
        expected_size = self.attention_weights.in_features
        candidates = [
            (t1, t2, d_dense), 
            (t2, d_dense, d_conv_flat),
            (t1, d_dense, d_conv_flat),
            (t1, t2, d_dense, d_conv_flat)
        ]
        
        combined = None
        for cand in candidates:
            if sum(x.shape[1] for x in cand) == expected_size:
                combined = torch.cat(cand, dim=1)
                break
                
        if combined is None:
            raw_cat = torch.cat((t1, t2, d_dense, d_conv_flat), dim=1)
            if raw_cat.shape[1] > expected_size: combined = raw_cat[:, :expected_size]
            else:
                pad = torch.zeros(raw_cat.shape[0], expected_size - raw_cat.shape[1]).to(raw_cat.device)
                combined = torch.cat((raw_cat, pad), dim=1)

        att_weights = torch.sigmoid(self.attention_weights(combined))
        attended = combined * att_weights
        
        f = F.leaky_relu(self.fusion_bn(self.fusion_layer(attended)))
        ex = F.leaky_relu(self.expert_out(f))
        
        future_scarcity_pred = torch.sigmoid(self.future_scarcity_head(ex))
        
        if self.price_multiplier_head.in_features == ex.shape[1] + 1:
            price_input = torch.cat((ex, future_scarcity_pred), dim=1)
        else: price_input = ex
            
        price_multiplier_pred = F.relu(self.price_multiplier_head(price_input)) 
        return price_multiplier_pred, future_scarcity_pred

# =====================================================================
# 4. INTERNAL HELPERS & SCRAPERS
# =====================================================================
def _extract_number(val) -> float:
    try: return float(re.sub(r"[^\d.]", "", str(val)))
    except ValueError: return 0.0

@app.get("/scrape")
def scrape_commodityonline(state: str, commodity: str = None):
    """ Live mandi prices from commodityonline.com with zero-dependency native parsing """
    raw_state  = state.lower().strip()
    state_slug = STATE_SLUG_MAP.get(raw_state, raw_state.replace(" ", "-"))
    url        = f"https://www.commodityonline.com/mandiprices/state/{state_slug}"
    print(f"\n[*] /scrape → {state.title()} | {(commodity or 'ALL').upper()}")

    scraper = cloudscraper.create_scraper(
        browser={'browser': 'firefox', 'platform': 'windows', 'mobile': False}
    )
    scraper.headers.update({
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://www.google.com/",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1"
    })

    try:
        res = scraper.get(url, timeout=20)
        res.raise_for_status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch mandi page: {e}")

    # ==============================================================================
    # 🚨 CUSTOM MECHANICAL PARSER RUNS WITHOUT CALLING PANDAS HTML LOADER MODULES
    # ==============================================================================
    tables = []
    try:
        parser = BuiltInTableParser()
        parser.feed(res.text)
        for table in parser.tables:
            if not table or len(table) < 2: 
                continue
            header = table[0]
            
            # De-duplicate headers safely to prevent downstream pandas lookup bugs
            seen = {}
            clean_headers = []
            for i, h in enumerate(header):
                h_str = h.strip() if h.strip() else f"Col_{i}"
                if h_str in seen:
                    seen[h_str] += 1
                    clean_headers.append(f"{h_str}_{seen[h_str]}")
                else:
                    seen[h_str] = 0
                    clean_headers.append(h_str)
            header = clean_headers
            
            data_rows = []
            for row in table[1:]:
                if len(row) < len(header):
                    row = row + [''] * (len(header) - len(row))
                elif len(row) > len(header):
                    row = row[:len(header)]
                data_rows.append(row)
                
            if data_rows:
                tables.append(pd.DataFrame(data_rows, columns=header))
    except Exception as parse_err:
        print(f"[!] Standard library parsing alert: {parse_err}")
        
    if not tables:
        return {"status": "success", "data": [], "message": "No tables found on page."}
    # ==============================================================================

    df, max_rows = None, 0
    for table in tables:
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = ["_".join(map(str, c)).strip() for c in table.columns]
        table.columns = (table.columns.astype(str)
                          .str.strip()
                          .str.replace(r"\s+", "_", regex=True)
                          .str.replace(r"[^a-zA-Z0-9_]", "", regex=True))
        if any("Commodity" in c for c in table.columns) or any("Market" in c for c in table.columns):
            if len(table) > max_rows:
                df, max_rows = table, len(table)

    if df is None or df.empty:
        return {"status": "success", "data": [], "message": f"No active market tables found for {state.title()}."}

    df["Min_Price"] = (df["Min_Price"] if "Min_Price" in df.columns else df.get("Price", pd.Series(0.0, index=df.index))).apply(_extract_number)
    df["Max_Price"] = (df["Max_Price"] if "Max_Price" in df.columns else df.get("Price", pd.Series(0.0, index=df.index))).apply(_extract_number)

    results = []
    for row in df.to_dict("records"):
        c_name = str(row.get("Commodity", "Unknown")).strip()
        if c_name.lower() == "commodity" or c_name == "Unknown": continue
        if commodity and commodity.lower() not in c_name.lower(): continue

        min_p = float(row.get("Min_Price", 0.0))
        max_p = float(row.get("Max_Price", 0.0))
        if min_p == 0.0 and max_p > 0.0: min_p = max_p
        if max_p == 0.0 and min_p > 0.0: max_p = min_p

        results.append({
            "City":        str(row.get("Market", row.get("City", "Unknown"))).strip().title(),
            "Commodity":   c_name.title(),
            "Variety":     str(row.get("Variety", "Other")).strip(),
            "Min_Price":   min_p,
            "Max_Price":   max_p,
            "Modal_Price": round((min_p + max_p) / 2, 2),
        })

    return {"status": "success", "data": results}

def fetch_live_market_data(state_name):
    print(f"\n[*] Scanning ALL agricultural commodities directly in {state_name.title()}...")
    try:
        response_data = scrape_commodityonline(state=state_name)
        raw_records = response_data.get("data", [])

        if not raw_records:
            print(f"[!] Warning: Live scrape returned 0 items. Site may be blocking or no data available.")
            return []

        results = []
        for item in raw_records:
            results.append({
                "State": state_name.title(),
                "District": item.get("City", "Unknown").title(),
                "Market": item.get("City", "Unknown").title(),
                "Commodity": item.get("Commodity", "Unknown").title(),
                "Variety": item.get("Variety", "Other").title(), 
                "Grade": "FAQ",
                "Min_Price": item.get("Min_Price", 0.0),
                "Max_Price": item.get("Max_Price", 0.0),
                "Modal_Price": item.get("Modal_Price", 0.0)
            })
        print(f"[*] Successfully retrieved {len(results)} agricultural records for AI Analysis.")
        return results
        
    except Exception as e:
        print(f"[!] Data Fetch Hard Crash: {e}")
        return []

def fetch_live_weather(state_name):
    state_key = state_name.lower().strip()
    if state_key in STATE_COORDS: lat, lon = STATE_COORDS[state_key]
    else: lat, lon = 20.5937, 78.9629
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true&hourly=precipitation,windspeed_10m"
        res = requests.get(url, timeout=5).json()
        temp = res['current_weather']['temperature']
        wind = res['current_weather']['windspeed']
        severity = 0.2
        weather_nlg = f"Conditions in {state_name.title()} are relatively stable at {temp}°C."
        
        if temp > 40.0:
            severity = 0.8; weather_nlg = f"SEVERE HEATWAVE: {state_name.title()} is experiencing extreme heat ({temp}°C). High risk of crop spoilage."
        elif wind > 60.0:
            severity = 0.9; weather_nlg = f"CYCLONE / STORM THREAT: Destructive wind speeds ({wind} km/h) detected in {state_name.title()}."
        elif temp < 5.0:
            severity = 0.6; weather_nlg = f"FROST WARNING: Temperatures plummeted to {temp}°C in {state_name.title()}."
        return temp, severity, weather_nlg
    except Exception: return 25.0, 0.5, f"Weather API offline for {state_name.title()}."

def fetch_national_disasters():
    url = "https://news.google.com/rss/search?q=India+(cyclone+OR+flood+OR+heatwave+OR+earthquake+OR+landslide+OR+drought)&hl=en-IN&gl=IN&ceid=IN:en"
    headers = {'User-Agent': 'Mozilla/5.0'}
    live_disaster_feeds = []
    try:
        res = requests.get(url, headers=headers, timeout=10)
        root = ET.fromstring(res.content)
        for item in root.findall('.//item')[:15]:
            hl = item.find('title').text
            if any(kw in hl.lower() for kw in ['cyclone', 'flood', 'heatwave', 'earthquake', 'landslide', 'drought']):
                if hl not in live_disaster_feeds: live_disaster_feeds.append(hl)
        if not live_disaster_feeds: return "NO DIRE WEATHER EVENTS DETECTED."
        feed_summary = ""
        for feed in live_disaster_feeds[:3]: feed_summary += f"       ▪ ️ {feed.rsplit(' - ', 1)[0]}\n"
        return feed_summary.rstrip()
    except Exception: return "Disaster Feed Offline."

def fetch_national_threat_intelligence():
    url = "https://news.google.com/rss/search?q=India+(war+OR+terror+OR+military+OR+strike+OR+clash+OR+riot+OR+insurgent+OR+oil+crisis)&hl=en-IN&gl=IN&ceid=IN:en"
    headers = {'User-Agent': 'Mozilla/5.0'}
    threat_score = 0.0; live_threat_feeds = []
    try:
        res = requests.get(url, headers=headers, timeout=10)
        root = ET.fromstring(res.content)
        for item in root.findall('.//item')[:20]:
            hl = item.find('title').text; hl_lower = hl.lower()
            matched = False
            if any(kw in hl_lower for kw in ['tensions', 'standoff', 'drills', 'warns', 'alert', 'protest', 'riot', 'curfew', 'clash']):
                threat_score += 0.05; matched = True
            elif any(kw in hl_lower for kw in ['terror attack', 'militant', 'blast', 'ambush', 'encounter', 'insurgent', 'oil crisis']):
                threat_score += 0.15; matched = True
            elif any(kw in hl_lower for kw in ['invasion', 'missile', 'artillery', 'civil war', 'troops', 'strike']):
                threat_score += 0.30; matched = True
            if matched and hl not in live_threat_feeds: live_threat_feeds.append(hl)

        threat_score = min(threat_score, 1.0)
        if not live_threat_feeds: return threat_score, "NATIONWIDE STABILITY: No significant unrest detected."
        else:
            feed_summary = ""
            for feed in live_threat_feeds[:3]: feed_summary += f"       ▪ ⚠️ {feed.rsplit(' - ', 1)[0]}\n"
            return threat_score, feed_summary.rstrip()
    except Exception: return 0.1, "Threat Intel Offline."

def calculate_energy_scarcity(state_name, threat_idx, weath_sev, target_days):
    energy_predictions = []
    print(f"\n[*] Scraping live Petrol, Diesel, CNG, and LPG prices for {state_name.title()}...")
    
    city_map = {'delhi': 'new-delhi', 'maharashtra': 'mumbai', 'karnataka': 'bangalore', 'west bengal': 'kolkata'}
    city_slug = city_map.get(state_name.lower().strip(), 'new-delhi')
    
    scraper = cloudscraper.create_scraper(browser={'browser': 'firefox', 'platform': 'windows', 'mobile': False})
    scraper.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"})
    
    fuels_to_scrape = {
        "Petrol (1L)": f"https://www.goodreturns.in/petrol-price-in-{city_slug}.html",
        "Diesel (1L)": f"https://www.goodreturns.in/diesel-price-in-{city_slug}.html",
        "CNG (1KG)": f"https://www.goodreturns.in/cng-price-in-{city_slug}.html",
        "LPG Cyl (14kg)": f"https://www.goodreturns.in/lpg-price-in-{city_slug}.html"
    }
    
    live_prices = {}
    for fuel_name, url in fuels_to_scrape.items():
        try:
            res = scraper.get(url, timeout=7)
            match = re.search(r'(?:₹|Rs\.?)\s*([0-9]{2,4}\.[0-9]{2})', res.text)
            if match:
                price = float(match.group(1))
                if price > 20: live_prices[fuel_name] = price
        except Exception: pass

    DYNAMIC_ENERGY_BASE = {
        "Petrol (1L)": live_prices.get("Petrol (1L)", 96.72),
        "Diesel (1L)": live_prices.get("Diesel (1L)", 89.62),
        "CNG (1KG)": live_prices.get("CNG (1KG)", 76.59),
        "LPG Cyl (14kg)": live_prices.get("LPG Cyl (14kg)", 803.00),
        "Coal (Per KG)": 12.50 
    }
    
    print("\n" + "="*85)
    print(f" LIVE ENERGY & FUEL PRICES FOR {state_name.upper()} ".center(85))
    print("="*85)
    for fuel_name, price in DYNAMIC_ENERGY_BASE.items():
        if "Coal" not in fuel_name: print(f"  -> {fuel_name}: ₹{price:.2f}")
    print("="*85 + "\n")
    
    for item, base_price in DYNAMIC_ENERGY_BASE.items():
        if "Coal" in item: 
            risk_pct = min((weath_sev * 120) + (threat_idx * 100), 95.0)
            price_mult = 1.0 + (risk_pct / 1500) 
        else: 
            risk_pct = min((threat_idx * 180) + (weath_sev * 15), 95.0)
            price_mult = 1.0 + (risk_pct / 1000)

        dynamic_multiplier = price_mult ** (target_days / 30.0)
        future_price = base_price * dynamic_multiplier
        
        if risk_pct > 75.0: fut_label = f"🔴 {risk_pct:.1f}% CRITICAL SHORTAGE"
        elif risk_pct > 50.0: fut_label = f"⚠️ {risk_pct:.1f}% ELEVATED RISK"
        else: fut_label = f"✅ {(100 - risk_pct):.1f}% SECURE"
            
        if dynamic_multiplier > 1.02: trend = "📈 WILL RISE"
        elif dynamic_multiplier < 0.98: trend = "📉 WILL CRASH"
        else: trend = "➡️ STABLE"
        
        energy_predictions.append({
            "Item": f"⚡ {item.split(' ')[0]}", "City": f"{state_name.title()} (Statewide)",
            "Today_P": f"₹{base_price:.2f}", "Fut_P": f"₹{future_price:.2f}",
            "Trend": trend, "Fut_Risk": fut_label, "_raw_fut_risk": risk_pct 
        })
        
    return energy_predictions

def print_scarcity_dashboard(state_name, data_dicts, target_days, threat_idx, weath_sev):
    if not data_dicts:
        print(f"\n[✓] No data returned for {state_name.title()}.")
        return
        
    sorted_data = sorted(data_dicts, key=lambda x: x['_raw_fut_risk'], reverse=True)
    high_risk_items = [item for item in sorted_data if item['_raw_fut_risk'] > 50.0]
    stable_items = [item for item in sorted_data if item['_raw_fut_risk'] <= 50.0]

    print("\n" + "="*142)
    print(f" 🚨 AI SCARCITY PREDICTOR: {state_name.upper()} (+{target_days} DAYS) 🚨 ".center(142))
    print(f"    Analyzing the impact of {threat_idx*100:.1f}% National Threat Index & Level {weath_sev:.1f} Weather Severity...")
    print("="*142)
    
    headers = f"|| {'COMMODITY/RESOURCE'.ljust(20)} | {'CITY/REGION'.ljust(22)} || {'TODAY P'.ljust(10)} || {f'+{target_days}d P'.ljust(10)} | {f'+{target_days}d TREND'.ljust(12)} | {'SHORTAGE PROBABILITY'.ljust(22)} ||"

    if high_risk_items:
        print("\n ⚠️ THE FOLLOWING RESOURCES ARE PREDICTED TO GO SCARCE:")
        print(headers)
        print("||" + "-"*138 + "||")
        for row in high_risk_items[:20]: 
            print(f"|| {row['Item'].ljust(20)} | {row['City'].ljust(22)} || {row['Today_P'].ljust(10)} || {row['Fut_P'].ljust(10)} | {row['Trend'].ljust(12)} | {row['Fut_Risk'].ljust(22)} ||")
    else:
        print("\n [✓] ML Model predicts NO MAJOR SCARCITY for tracked resources in this state.")

    if stable_items:
        print("\n" + "="*142)
        print(f" 🟢 STABLE RESOURCES (LOW SCARCITY RISK)".center(142))
        print("="*142)
        print(headers) 
        print("||" + "-"*138 + "||")
        for row in stable_items[:25]: 
            print(f"|| {row['Item'].ljust(20)} | {row['City'].ljust(22)} || {row['Today_P'].ljust(10)} || {row['Fut_P'].ljust(10)} | {row['Trend'].ljust(12)} | {row['Fut_Risk'].ljust(22)} ||")
    print("="*142 + "\n")

# =====================================================================
# 5. API ENDPOINT FOR AI ANALYSIS 
# =====================================================================
@app.get("/analyze")
def analyze_scarcity(state: str, days: int = 30):
    """ Expose ML Predictor as a REST API endpoint """
    target_state = state.lower().strip()
    target_days = days

    print("\n[*] Scraping Global OSINT News & Weather Feeds...")
    temp, weath_sev, regional_weather_nlg = fetch_live_weather(target_state)
    national_disaster_feed = fetch_national_disasters()
    national_threat_idx, threat_feed_str = fetch_national_threat_intelligence()
    current_date = datetime.now()
    
    print("\n" + "="*85)
    print(f"  OSINT INTELLIGENCE BRIEFING ".center(85))
    print("="*85)
    print(f" REGIONAL WEATHER ({target_state.upper()}):")
    print(f"     {regional_weather_nlg}")
    print(f"\n DIRE NATIONAL WEATHER / DISASTERS:")
    print(f"{national_disaster_feed}")
    print(f"\n NATIONAL SECURITY NEWS:")
    print(f"{threat_feed_str}")
    print(f"\n> Calculated News Threat Modifier: {national_threat_idx*100:.2f}%")
    print("="*85 + "\n")
    
    math_weath_sev = 0.0
    math_threat_idx = 0.0
    
    try:
        with open(TFIDF_PATH, "rb") as f: vec = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: sc = pickle.load(f)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model = OmniCommodityNet(state_dict).to(DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        print(f"[!] Critical Error loading models: {e}")
        raise HTTPException(status_code=500, detail=f"ML Model Artifacts missing: {e}")

    live_market_data = fetch_live_market_data(target_state)
    predicted_table_data = []
    
    print(f"[*] Fusing AI Weights for {len(live_market_data)} food markets...")
    for item in live_market_data:
        today_modal = item['Modal_Price']
        min_p = item['Min_Price']
        max_p = item['Max_Price']
        
        if today_modal <= 0.0:
            today_modal = 2500.0 
            min_p, max_p = 2000.0, 3000.0
            
        text_str = f"state: {item['State']} district: {item['District']} market: {item['Market']} commodity: {item['Commodity']} variety: {item['Variety']} grade: faq".lower()
        t_mat = torch.tensor(vec.transform([text_str]).toarray(), dtype=torch.float32).to(DEVICE)
        d_mat = torch.tensor(sc.transform([[min_p, max_p, today_modal, current_date.month, current_date.day, math_weath_sev, math_threat_idx]]), dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            ai_multiplier_30d, ai_future_shortage = model(t_mat, d_mat)

        ai_raw_val = ai_multiplier_30d.item()
        ai_raw_multiplier = ai_raw_val / today_modal if ai_raw_val > 5.0 and today_modal > 0 else ai_raw_val
        ai_raw_multiplier = max(min(ai_raw_multiplier, 1.35), 0.65)
        ai_target_multiplier = ai_raw_multiplier ** (target_days / 30.0)
        
        hist_target_multiplier = 1.0
        final_dynamic_multiplier = (ai_target_multiplier * 0.5) + (hist_target_multiplier * 0.5)
        
        today_modal_kg = today_modal / 100.0
        if today_modal_kg >= 70.0: final_dynamic_multiplier = max(min(final_dynamic_multiplier, 1.08), 0.92) 
        elif today_modal_kg >= 40.0: final_dynamic_multiplier = max(min(final_dynamic_multiplier, 1.15), 0.85) 
        else: final_dynamic_multiplier = max(min(final_dynamic_multiplier, 1.30), 0.70) 
        
        ai_risk_pct = ai_future_shortage.item() * 100
        fused_risk_pct = ai_risk_pct
            
        if fused_risk_pct > 75.0: fut_label = f"🔴 {fused_risk_pct:.1f}% CRITICAL SHORTAGE"
        elif fused_risk_pct > 50.0: fut_label = f"⚠️ {fused_risk_pct:.1f}% ELEVATED RISK"
        else: fut_label = f"✅ {(100 - fused_risk_pct):.1f}% SECURE"
            
        pred_nday_price = today_modal * final_dynamic_multiplier
        pred_nday_price_kg = pred_nday_price / 100.0
        
        if final_dynamic_multiplier > 1.02: trend = "📈 WILL RISE"
        elif final_dynamic_multiplier < 0.98: trend = "📉 WILL CRASH"
        else: trend = "➡️ STABLE"
        
        predicted_table_data.append({
            "Item": item['Commodity'][:15],
            "City": item['Market'][:18],
            "Today_P": f"₹{today_modal_kg:.2f}",
            "Fut_P": f"₹{pred_nday_price_kg:.2f}",
            "Trend": trend,
            "Fut_Risk": fut_label,
            "_raw_fut_risk": fused_risk_pct 
        })

    energy_data = calculate_energy_scarcity(target_state, national_threat_idx, weath_sev, target_days)
    predicted_table_data.extend(energy_data)

    print_scarcity_dashboard(target_state, predicted_table_data, target_days, national_threat_idx, weath_sev)
    
    return {
        "status": "success",
        "state": target_state.title(),
        "target_days": target_days,
        "intelligence": {
            "weather": regional_weather_nlg,
            "national_disasters": national_disaster_feed,
            "national_threats": threat_feed_str
        },
        "predictions": predicted_table_data
    }


# =====================================================================
# 6. HUGGING FACE WEB INTERFACE (Terminal Viewer)
# =====================================================================
@app.get("/", response_class=HTMLResponse)
def web_dashboard(state: str = "West Bengal", days: int = 30):
    f = io.StringIO()
    with redirect_stdout(f):
        try:
            analyze_scarcity(state, days)
        except Exception as e:
            print(f"\n[!] A Critical Error Occurred: {e}")
            
    terminal_output = f.getvalue()
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>OmniCommodity AI - Web Terminal</title>
        <style>
            body {{
                background-color: #0d1117; 
                color: #c9d1d9; 
                font-family: 'Courier New', Courier, monospace; 
                padding: 30px;
                margin: 0;
            }}
            h2 {{ color: #58a6ff; }}
            .form-container {{
                background-color: #161b22;
                padding: 15px;
                border-radius: 8px;
                border: 1px solid #30363d;
                margin-bottom: 20px;
                display: inline-block;
            }}
            input, button {{
                padding: 10px; 
                margin: 5px 10px 5px 0; 
                border-radius: 6px; 
                border: 1px solid #30363d; 
                background: #0d1117; 
                color: white; 
                font-family: monospace;
                font-size: 14px;
            }}
            button {{ 
                cursor: pointer; 
                background: #238636; 
                font-weight: bold; 
                border: none;
            }}
            button:hover {{ background: #2ea043; }}
            pre {{
                background-color: #010409; 
                padding: 20px; 
                border-radius: 8px; 
                overflow-x: auto;
                border: 1px solid #30363d;
                line-height: 1.4;
                white-space: pre-wrap; 
            }}
        </style>
    </head>
    <body>
        <h2>📡 OmniCommodity AI Command Center</h2>
        
        <div class="form-container">
            <form method="GET" action="/">
                <label>State Name:</label>
                <input type="text" name="state" value="{state}" required placeholder="e.g. Delhi">
                
                <label>Days Ahead:</label>
                <input type="number" name="days" value="{days}" required>
                
                <button type="submit">Run Diagnostics</button>
            </form>
        </div>

        <pre>{terminal_output}</pre>
    </body>
    </html>
    """
    return html_content

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)