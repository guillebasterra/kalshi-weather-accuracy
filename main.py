import os
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime
import base64
import re
from dotenv import load_dotenv
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import serialization

# --- CONFIGURATION ---
load_dotenv()
CITY_CODE = "LAX"
SERIES_TICKER = f"KXHIGH{CITY_CODE}"
# Analyze the past week
DATES = [
    "2025-12-15", "2025-12-16", "2025-12-17", 
    "2025-12-18", "2025-12-19", "2025-12-20", "2025-12-21"
]
NOAA_STATION_ID = "GHCND:USW00023174"
BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# --- AUTHENTICATION ---
def get_auth_headers(method, path):
    key_id = os.getenv("KALSHI_KEY_ID")
    private_key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")
    
    if not key_id or not private_key_path:
        raise ValueError("Check your .env file")

    with open(private_key_path, "rb") as f:
        private_key = serialization.load_pem_private_key(f.read(), password=None)

    ts = str(int(datetime.datetime.now().timestamp() * 1000))
    msg = f"{ts}{method}{path}".encode('utf-8')
    signature = private_key.sign(
        msg,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256()
    )
    return {
        "Content-Type": "application/json",
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode('utf-8'),
        "KALSHI-ACCESS-TIMESTAMP": ts
    }

# --- HELPER: PARSE BINS ---
def parse_bin_midpoint(title):
    # Matches "70-71°"
    match = re.search(r'(\d+)-(\d+)°', title)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2
    
    # Matches ">90°"
    match = re.search(r'>(\d+)°', title)
    if match:
        val = float(match.group(1))
        return val + 1.0 # Approximation for visualization
    
    # Matches "<50°"
    match = re.search(r'<(\d+)°', title)
    if match:
        val = float(match.group(1))
        return val - 1.0 # Approximation
        
    return None

# --- DATA FETCHING ---

def get_event_bins(date_str):
    """
    1. Determine Event Ticker (e.g. KXHIGHLAX-25DEC20)
    2. Fetch all markets (bins) for that event
    """
    dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
    date_ticker_part = dt.strftime("%y%b%d").upper()
    event_ticker = f"{SERIES_TICKER}-{date_ticker_part}"
    
    path = "/markets"
    url = f"{BASE_URL}{path}"
    
    # We filter by the event_ticker to get all its bins
    params = {"event_ticker": event_ticker}
    headers = get_auth_headers("GET", path)
    
    try:
        resp = requests.get(url, headers=headers, params=params)
        resp.raise_for_status()
        markets = resp.json().get('markets', [])
        print(f"   Event {event_ticker}: Found {len(markets)} bins")
        return markets
    except Exception as e:
        print(f"   Error getting bins for {date_str}: {e}")
        return []

def get_bin_prices(market_tickers, date_str):
    """
    Batch download price history (candlesticks) for all bins
    """
    if not market_tickers: return []
    
    # Window: 1 day before to 1 day after
    dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
    start_ts = int((dt - datetime.timedelta(days=1)).timestamp())
    end_ts = int((dt + datetime.timedelta(days=1, hours=18)).timestamp())

    path = "/markets/candlesticks"
    url = f"{BASE_URL}{path}"
    
    # Kalshi allows batch fetching (comma separated tickers)
    # We might need to chunk if > 100 bins, but weather usually has ~30-50
    tickers_str = ",".join(market_tickers)
    
    params = {
        "market_tickers": tickers_str,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "period_interval": 60 # 60 minutes = 1 hour
    }
    
    headers = get_auth_headers("GET", path)
    resp = requests.get(url, headers=headers, params=params)
    if resp.status_code != 200:
        return []
    
    data = resp.json()
    # The batch endpoint returns 'markets' containing ticker and candlesticks
    return data.get('markets', []) or data.get('market_candlesticks', []) or data.get('candlesticks', []) or []

def get_noaa_actuals(dates):
    token = os.getenv("NOAA_TOKEN")
    results = {}
    print(f"1. Fetching NOAA Ground Truth...")
    url = "https://www.ncdc.noaa.gov/cdo-web/api/v2/data"
    params = {
        "datasetid": "GHCND",
        "stationid": NOAA_STATION_ID,
        "startdate": dates[0],
        "enddate": dates[-1],
        "datatypeid": "TMAX",
        "units": "standard",
        "limit": 100
    }
    resp = requests.get(url, headers={"token": token}, params=params)
    if resp.status_code == 200:
        results_data = resp.json().get('results', [])
        if not results_data:
            print(f"   Warning: NOAA returned no data for these dates.")
        for item in results_data:
            d_str = item['date'].split('T')[0]
            results[d_str] = item['value']
            print(f"   {d_str}: {item['value']}°F")
    else:
        print(f"   Error: NOAA API returned {resp.status_code} - {resp.text}")
    return results

# --- ANALYTICS ---

def analyze_and_plot(all_consensus):
    """
    Generates per-day plots and aggregate statistics.
    """
    if not all_consensus:
        print("No consensus data to analyze.")
        return

    full_df = pd.DataFrame(all_consensus)
    full_df['error'] = full_df['prediction'] - full_df['actual']
    full_df['abs_error'] = full_df['error'].abs()
    
    # Calculate "hours remaining" until the end of the target day (approx result time)
    # We'll use 23:59:59 of the target date as T=0
    def calc_hours_remaining(row):
        target_end = datetime.datetime.strptime(row['date_group'], "%Y-%m-%d") + datetime.timedelta(hours=23, minutes=59, seconds=59)
        delta = target_end - row['timestamp']
        return delta.total_seconds() / 3600.0

    full_df['hours_remaining'] = full_df.apply(calc_hours_remaining, axis=1)

    # --- STATISTICS ---
    print("\n--- ACCURACY STATISTICS ---")
    
    # 1. Overall Accuracy
    mae = full_df['abs_error'].mean()
    print(f"Overall Mean Absolute Error (MAE): {mae:.2f}°F")

    # 2. Convergence Analysis
    # Definition: Time (hours before end of day) when error stayed <= 1.0°F
    convergence_stats = []
    
    for date_group in full_df['date_group'].unique():
        day_df = full_df[full_df['date_group'] == date_group].sort_values('timestamp')
        actual_temp = day_df['actual'].iloc[0]
        
        # Check if it converged
        # We look backwards from the end. Find the first point where error > threshold.
        # Everything after that point is "converged".
        threshold = 1.5 # degrees
        
        # Filter for points where error > threshold
        divergent_points = day_df[day_df['abs_error'] > threshold]
        
        if divergent_points.empty:
            # Always accurate
            convergence_time = day_df['hours_remaining'].max()
            converged = True
        else:
            last_divergence = divergent_points['timestamp'].max()
            # Convergence starts immediately after the last divergence
            converged_df = day_df[day_df['timestamp'] > last_divergence]
            if not converged_df.empty:
                convergence_time = converged_df['hours_remaining'].max()
                converged = True
            else:
                convergence_time = 0
                converged = False
        
        final_error = day_df['abs_error'].iloc[-1]
        
        convergence_stats.append({
            'date': date_group,
            'actual': actual_temp,
            'final_error': final_error,
            'converged': converged,
            'hours_before_end': convergence_time if converged else 0
        })

    stats_df = pd.DataFrame(convergence_stats)
    print("\nPer-Day Performance:")
    print(stats_df.to_string(index=False))
    
    avg_conv_time = stats_df[stats_df['converged']]['hours_before_end'].mean()
    print(f"\nAverage hours before end-of-day that markets settled within 1.5°F: {avg_conv_time:.1f} hours")
    
    win_rate = (stats_df['final_error'] <= 1.5).mean() * 100
    print(f"Win Rate (Final prediction within 1.5°F): {win_rate:.1f}%")

    # --- PLOTTING ---
    print("\nGenerating charts...")
    unique_days = full_df['date_group'].unique()
    
    for i, date_group in enumerate(unique_days):
        day_data = full_df[full_df['date_group'] == date_group]
        if day_data.empty: continue
        
        actual = day_data['actual'].iloc[0]
        
        plt.figure(figsize=(10, 5))
        plt.plot(day_data['timestamp'], day_data['prediction'], label='Market Consensus', color='#007acc', lw=2)
        plt.axhline(y=actual, color='green', linestyle='--', label=f'Actual ({actual}°F)', lw=2)
        
        # Shade the error region
        plt.fill_between(day_data['timestamp'], day_data['prediction'], actual, color='gray', alpha=0.1)
        
        plt.title(f"Kalshi Prediction vs Actual: {date_group} (LAX)")
        plt.ylabel("Temperature (°F)")
        plt.xlabel("Date/Time")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add stats to plot
        day_stat = stats_df[stats_df['date'] == date_group].iloc[0]
        stat_text = (
                     f"Final Error: {day_stat['final_error']:.1f}°F\n"
                     f"Converged: {day_stat['hours_before_end']:.1f}h prior"
                    )
        plt.text(0.02, 0.95, stat_text, transform=plt.gca().transAxes, 
                 fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        # In a script, plt.show() blocks. We might want to save or just show sequentially.
        # For this interactive environment, showing separate figures works best if they are separate calls or just sequential.
        print(f"Displaying chart for {date_group}...")
        plt.show() 

# --- MAIN LOGIC ---

def main():
    actuals = get_noaa_actuals(DATES)
    all_consensus = []

    print("\n2. Reconstructing Market Consensus from Bins...")
    
    for d in DATES:
        if d not in actuals: continue
        
        # A. Get Bins
        markets = get_event_bins(d)
        if not markets: continue
        
        # Map Ticker -> Midpoint
        ticker_map = {}
        valid_tickers = []
        for m in markets:
            title = m.get('title', '')
            mid = parse_bin_midpoint(title)
            if mid:
                ticker_map[m['ticker']] = mid
                valid_tickers.append(m['ticker'])
        
        if not valid_tickers:
            print(f"   No valid tickers found for {d}")
            continue
        
        # B. Get Prices (Candlesticks)
        history_data = get_bin_prices(valid_tickers, d)
        
        # C. Process into DataFrame
        records = []
        for m_hist in history_data:
            ticker = m_hist.get('market_ticker') or m_hist.get('ticker')
            mid = ticker_map.get(ticker)
            
            candles = m_hist.get('candlesticks', [])
            for candle in candles:
                price = candle.get('price')
                if price is None: continue
                if isinstance(price, dict):
                    price = price.get('close') or price.get('last') or 0
                
                ts = datetime.datetime.fromtimestamp(candle['end_period_ts'])
                
                records.append({
                    'timestamp': ts,
                    'midpoint': mid,
                    'price_weight': price / 100.0 # Convert to probability
                })
                
        if not records:
            print(f"   No trading volume found for {d}")
            continue

        # D. Calculate Weighted Average (The "Market Prediction")
        df = pd.DataFrame(records)
        
        # Pivot: Index=Time, Columns=Bin, Value=Prob
        df_pivot = df.pivot_table(index='timestamp', columns='midpoint', values='price_weight', aggfunc='mean')
        df_pivot = df_pivot.ffill().fillna(0) # Fill gaps
        
        # Weighted Avg Formula: Sum(Mid * Prob) / Sum(Prob)
        def get_weighted_avg(row):
            total_prob = row.sum()
            if total_prob < 0.10: return None # Filter illiquid hours
            return sum(row.index * row.values) / total_prob

        daily_consensus = df_pivot.apply(get_weighted_avg, axis=1)
        
        # Store for plotting
        for ts, val in daily_consensus.items():
            if pd.notnull(val):
                all_consensus.append({
                    'timestamp': ts,
                    'prediction': val,
                    'actual': actuals[d],
                    'date_group': d
                })

    # --- ANALYZE ---
    analyze_and_plot(all_consensus)

if __name__ == "__main__":
    main()