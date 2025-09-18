import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests  # Added for fetching S&P 500 list

# Function to fetch the current S&P 500 ticker list with retry mechanism
def get_sp500_tickers():
    # Try multiple data sources
    sources = [
        {
            'name': 'Wikipedia',
            'url': 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies',
            'parser': 'wikipedia'
        },
        {
            'name': 'Yahoo Finance',
            'url': 'https://finance.yahoo.com/quote/%5EGSPC/components/',
            'parser': 'yahoo'
        }
    ]
    
    for source in sources:
        print(f"Trying {source['name']}...")
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                # Create a session with proper headers to avoid 403 Forbidden
                session = requests.Session()
                session.headers.update({
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
                    'Accept-Language': 'en-US,en;q=0.5',
                    'Accept-Encoding': 'gzip, deflate',
                    'Connection': 'keep-alive',
                    'Upgrade-Insecure-Requests': '1',
                })
                
                # Add exponential backoff delay
                import time
                if attempt > 0:
                    delay = 2 ** attempt  # 2, 4, 8 seconds
                    print(f"Retry attempt {attempt + 1}/{max_retries}, waiting {delay} seconds...")
                    time.sleep(delay)
                else:
                    time.sleep(1)  # Initial delay
                
                response = session.get(source['url'], timeout=15)
                response.raise_for_status()  # Raises an HTTPError for bad responses
                
                # Parse the HTML content based on source
                if source['parser'] == 'wikipedia':
                    sp500 = pd.read_html(response.text)[0]
                    tickers = sp500['Symbol'].tolist()
                elif source['parser'] == 'yahoo':
                    # For Yahoo Finance, we'll use a different approach
                    # This is a simplified version - you might need to adjust based on actual page structure
                    sp500 = pd.read_html(response.text)
                    if sp500:
                        # Find the table with ticker symbols
                        for table in sp500:
                            if 'Symbol' in table.columns:
                                tickers = table['Symbol'].tolist()
                                break
                        else:
                            raise Exception("Could not find ticker symbols in Yahoo Finance page")
                    else:
                        raise Exception("Could not parse Yahoo Finance page")
                
                # Replace '.' with '-' in tickers (e.g., BRK.B to BRK-B for yfinance compatibility)
                tickers = [ticker.replace('.', '-') for ticker in tickers]
                print(f"Successfully fetched {len(tickers)} S&P 500 tickers from {source['name']}")
                return tickers
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 403:
                    print(f"403 Forbidden on attempt {attempt + 1}/{max_retries} for {source['name']}")
                    if attempt == max_retries - 1:
                        print(f"All retry attempts failed for {source['name']} due to 403 Forbidden")
                        break
                else:
                    print(f"HTTP Error {e.response.status_code} on attempt {attempt + 1} for {source['name']}")
                    break
            except Exception as e:
                print(f"Error on attempt {attempt + 1} for {source['name']}: {e}")
                if attempt == max_retries - 1:
                    break
        
        # If this source failed, try the next one
        print(f"Failed to fetch from {source['name']}, trying next source...")
    
    # If all attempts failed, use fallback
    print(f"Error fetching S&P 500 tickers after {max_retries} attempts")
    print("Using fallback static ticker list")
    return [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'JPM', 'WMT', 'V',
            'PG', 'KO', 'PEP', 'DIS', 'NFLX', 'INTC', 'AMD', 'CSCO', 'ORCL', 'IBM',
            'JNJ', 'PFE', 'MRK', 'ABBV', 'LLY', 'XOM', 'CVX', 'COP', 'BAC', 'WFC',
            'GS', 'MS', 'T', 'VZ', 'CMCSA', 'HD', 'LOW', 'NKE', 'SBUX', 'MCD',
            'CAT', 'DE', 'BA', 'LMT', 'RTX', 'GE', 'UNH', 'CI', 'CVS', 'COST',
            'ADBE', 'CRM', 'PYPL', 'SQ', 'SHOP', 'UBER', 'LYFT', 'ZM', 'DOCU', 'TWLO',
            'TGT', 'COF', 'AXP', 'SCHW', 'BLK', 'MMM', 'HON', 'UPS', 'FDX', 'DAL',
            'AAL', 'JBLU', 'GILD', 'AMGN', 'BMY', 'REGN', 'VRTX', 'DHR', 'TMO', 'ABT',
            'NEE', 'DUK', 'SO', 'EXC', 'SPGI', 'MCO', 'ICE', 'CME', 'QCOM', 'TXN',
            'AVGO', 'MU', 'LRCX', 'AMAT', 'KLAC', 'NOW', 'INTU', 'PANW', 'SNPS', 'CDNS'
        ]

# Function to get the last trading day with valid data
def get_last_trading_day():
    spy = yf.Ticker('SPY')
    try:
        hist = spy.history(period='5d', interval='1d')
        if hist.empty:
            print("No data retrieved for SPY. Check network or yfinance API.")
            return None
        hist = hist[hist['Volume'] > 0]
        if hist.empty:
            print("No trading days found in the last 5 days for SPY.")
            return None
        last_trading_day = hist.index[-1].strftime('%Y-%m-%d')
        print(f"Last trading day found: {last_trading_day}")
        return last_trading_day
    except Exception as e:
        print(f"Error fetching trading day data for SPY: {e}")
        return None

# Function to calculate 14-day RSI
def calculate_rsi(data, periods=14):
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1] if not rsi.empty else np.nan

# Placeholder for sentiment analysis (simulated)
def get_sentiment(ticker):
    import random
    print(f"Simulating sentiment for {ticker} (replace with real sentiment API)")
    return random.uniform(0, 1)  # Placeholder: 0 (negative) to 1 (positive)

# Function to calculate QoQ EPS growth using income_stmt
def get_qoq_eps_growth(stock):
    try:
        income_stmt = stock.income_stmt
        if income_stmt is None or income_stmt.empty:
            print(f"No income statement data for {stock.ticker}")
            return np.nan
        net_income = income_stmt.loc['Net Income'] if 'Net Income' in income_stmt.index else None
        shares = income_stmt.loc['Diluted Average Shares'] if 'Diluted Average Shares' in income_stmt.index else None
        if net_income is None or shares is None or len(net_income) < 2 or len(shares) < 2:
            print(f"No sufficient quarterly income data for {stock.ticker}")
            return np.nan
        recent_eps = net_income.iloc[0] / shares.iloc[0] if shares.iloc[0] != 0 else np.nan
        previous_eps = net_income.iloc[1] / shares.iloc[1] if shares.iloc[1] != 0 else np.nan
        if not np.isnan(recent_eps) and not np.isnan(previous_eps) and previous_eps != 0:
            qoq_growth = ((recent_eps - previous_eps) / abs(previous_eps)) * 100
            return qoq_growth
        return np.nan
    except Exception as e:
        print(f"Error fetching QoQ EPS growth for {stock.ticker}: {e}")
        return np.nan

# Function to fetch data for a single ticker
def fetch_stock_data(ticker, date):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period='20d', interval='1d')
        info = stock.info

        if date in hist.index.strftime('%Y-%m-%d'):
            volume = hist.loc[date]['Volume']
            close_price = hist.loc[date]['Close']
            rsi = calculate_rsi(hist)
            sentiment = get_sentiment(ticker)
            qoq_eps_growth = get_qoq_eps_growth(stock)
            market_cap = info.get('marketCap', np.nan)
            revenue = info.get('totalRevenue', np.nan)
            net_income = info.get('netIncomeToCommon', np.nan)
            pe_ratio = info.get('trailingPE', np.nan)
            eps = info.get('trailingEps', np.nan)
            debt_to_equity = info.get('debtToEquity', np.nan)

            prev_close = hist['Close'].iloc[-2] if len(hist) > 1 else close_price
            daily_return = ((close_price - prev_close) / prev_close) * 100 if prev_close != 0 else np.nan

            return {
                'Ticker': ticker,
                'Volume': volume,
                'Close Price': close_price,
                'Daily Return (%)': daily_return,
                'RSI': rsi,
                'Sentiment': sentiment,
                'QoQ EPS Growth (%)': qoq_eps_growth,
                'Market Cap': market_cap,
                'Total Revenue': revenue,
                'Net Income': net_income,
                'P/E Ratio': pe_ratio,
                'EPS': eps,
                'Debt to Equity': debt_to_equity
            }
        else:
            print(f"No data for {ticker} on {date}")
            return None
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

# Fetch S&P 500 tickers dynamically
tickers = get_sp500_tickers()

# Get last trading day's date
date = get_last_trading_day()
if date is None:
    print("Cannot proceed without a valid trading day. Exiting.")
    exit()

# Fetch data using threading
data = []
max_workers = 10  # Adjust based on system/API limits
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    future_to_ticker = {executor.submit(fetch_stock_data, ticker, date): ticker for ticker in tickers}
    for future in as_completed(future_to_ticker):
        result = future.result()
        if result is not None:
            data.append(result)

# Create DataFrame
df = pd.DataFrame(data)
if df.empty:
    print("No data retrieved. Check tickers, date, or network connection.")
    print(f"Attempted date: {date}")
    print(f"Tickers tried: {tickers}")
    exit()

# Debug filtering: Print stats before filtering
print("\nDataFrame before filtering:\n", df[['Ticker', 'Total Revenue', 'Net Income', 'Debt to Equity', 'P/E Ratio', 'RSI', 'Sentiment', 'QoQ EPS Growth (%)']].to_string(index=False))

# Filter for "better" financials and metrics
df = df[
    (df['Total Revenue'] > 5_000_000_000) &
    (df['Net Income'] > 500_000_000) &
    (df['Debt to Equity'] < 150) &
    (df['P/E Ratio'].between(5, 40)) &
    (df['RSI'].between(20, 80)) &
    (df['Sentiment'] > 0.3) &
    ((df['QoQ EPS Growth (%)'] > 0) | df['QoQ EPS Growth (%)'].isna())
]

if df.empty:
    print("No stocks meet the filtering criteria. Relaxed thresholds applied:")
    print("Revenue > $5B, Net Income > $500M, Debt/Equity < 150, P/E 5-40, RSI 20-80, Sentiment > 0.3, QoQ EPS Growth > 0 or NaN")
    exit()

# Rank stocks by a composite score
def normalize(series):
    return (series - series.min()) / (series.max() - series.min()) if series.max() != series.min() else series * 0

df['Revenue Score'] = normalize(df['Total Revenue'])
df['Net Income Score'] = normalize(df['Net Income'])
df['PE Score'] = normalize(-df['P/E Ratio'])
df['Sentiment Score'] = normalize(df['Sentiment'])
df['RSI Score'] = normalize(-abs(df['RSI'] - 50))
df['EPS Growth Score'] = normalize(df['QoQ EPS Growth (%)'].fillna(0))

# Composite score with QoQ EPS growth as a major factor
weights = {
    'Revenue Score': 0.2,
    'Net Income Score': 0.2,
    'PE Score': 0.15,
    'Sentiment Score': 0.1,
    'RSI Score': 0.1,
    'EPS Growth Score': 0.25
}
df['Composite Score'] = sum(df[metric] * weight for metric, weight in weights.items())

# Sort by composite score and select top 5
df = df.sort_values(by='Composite Score', ascending=False).head(5)

# Format output
df['Close Price'] = df['Close Price'].round(2)
df['Daily Return (%)'] = df['Daily Return (%)'].round(2)
df['RSI'] = df['RSI'].round(2)
df['Sentiment'] = df['Sentiment'].round(2)
df['QoQ EPS Growth (%)'] = df['QoQ EPS Growth (%)'].round(2)
df['P/E Ratio'] = df['P/E Ratio'].round(2)
df['EPS'] = df['EPS'].round(2)
df['Debt to Equity'] = df['Debt to Equity'].round(2)
df['Composite Score'] = df['Composite Score'].round(3)

def format_number(x):
    if isinstance(x, (int, float)) and not np.isnan(x):
        return f"{x:,.0f}" if x >= 1000 else x
    return x

df['Market Cap'] = df['Market Cap'].apply(format_number)
df['Total Revenue'] = df['Total Revenue'].apply(format_number)
df['Net Income'] = df['Net Income'].apply(format_number)

# Select columns for display
display_cols = [
    'Ticker', 'Volume', 'Close Price', 'Daily Return (%)', 'RSI', 'Sentiment',
    'QoQ EPS Growth (%)', 'Market Cap', 'Total Revenue', 'Net Income', 'P/E Ratio',
    'EPS', 'Debt to Equity', 'Composite Score'
]
df_display = df[display_cols]

# Display results
print(f"\nTop 5 Stocks with Best Financials, Sentiment, RSI, P/E, and QoQ EPS Growth for {date}\n")
print(df_display.to_string(index=False))

# Save to CSV and print file location
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(script_dir, 'top_stocks_analysis.csv')
os.makedirs(script_dir, exist_ok=True)  # Create directory if it doesn't exist
csv_path = os.path.abspath(csv_file)
df_display.to_csv(csv_file, index=False)
print(f"\nResults saved to: {csv_path}")