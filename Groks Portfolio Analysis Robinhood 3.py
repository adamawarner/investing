import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import os
import sys
import re
import argparse
import logging
try:
    import pdfplumber
except ImportError:
    pdfplumber = None
try:
    import pytesseract
except ImportError:
    pytesseract = None
try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PortfolioAnalyzer:
    def __init__(self, holdings_data):
        """
        Initialize portfolio analyzer with holdings data.
        
        holdings_data format: [
            {'ticker': 'AAPL', 'shares': 100, 'avg_price': 150.00},
            {'ticker': 'MSFT', 'shares': 50, 'avg_price': 300.00},
            ...
        ]
        """
        self.holdings_data = holdings_data
        self.portfolio_data = None
        self.benchmark_data = None
        self.analysis_results = None
        self.ticker_cache = {}  # Cache for yf.Ticker objects

    def fetch_current_prices(self, tickers, retries=3):
        """Fetch current market prices for given tickers with retry logic."""
        def get_price(ticker):
            for attempt in range(retries):
                try:
                    if ticker not in self.ticker_cache:
                        self.ticker_cache[ticker] = yf.Ticker(ticker)
                    stock = self.ticker_cache[ticker]
                    price = stock.info.get('regularMarketPrice')
                    if price is not None:
                        return ticker, price
                    # Fallback to historical data
                    hist = stock.history(period='1d', interval='1d')
                    if not hist.empty:
                        return ticker, hist['Close'].iloc[-1]
                    logger.warning(f"No data for {ticker} on attempt {attempt + 1}")
                    if attempt == retries - 1:
                        return ticker, None
                    time.sleep(1)
                except Exception as e:
                    logger.error(f"Error fetching {ticker} on attempt {attempt + 1}: {e}")
                    if attempt == retries - 1:
                        return ticker, None
                    time.sleep(1)
        
        prices = {}
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_ticker = {executor.submit(get_price, ticker): ticker for ticker in tickers}
            for future in as_completed(future_to_ticker):
                ticker, price = future.result()
                if price is not None:
                    prices[ticker] = price
        
        return prices
    
    def get_sp500_benchmark(self):
        """Get S&P 500 benchmark data (Close and Dividends)."""
        try:
            if 'SPY' not in self.ticker_cache:
                self.ticker_cache['SPY'] = yf.Ticker('SPY')
            spy = self.ticker_cache['SPY']
            hist = spy.history(period='1y', interval='1d', actions=True)
            if hist is None or hist.empty:
                logger.error("Could not fetch S&P 500 data")
                return None, None
            hist['Dividends'] = hist.get('Dividends', 0.0).fillna(0.0)
            total_return = (hist['Close'].iloc[-1] + hist['Dividends'].sum()) / hist['Close'].iloc[0] - 1
            return hist, total_return * 100
        except Exception as e:
            logger.error(f"Error fetching S&P 500: {e}")
            return None, None
    
    def calculate_portfolio_returns(self, periods=[30, 90, 180, 365]):
        """Calculate portfolio returns for specified periods."""
        portfolio_returns = {}
        for period in periods:
            try:
                start_date = (datetime.now() - timedelta(days=period)).strftime('%Y-%m-%d')
                portfolio_value_start = 0
                for holding in self.holdings_data:
                    if holding['ticker'] not in self.ticker_cache:
                        self.ticker_cache[holding['ticker']] = yf.Ticker(holding['ticker'])
                    stock = self.ticker_cache[holding['ticker']]
                    hist = stock.history(start=start_date, end=start_date)
                    if not hist.empty:
                        start_price = hist['Close'].iloc[0]
                        portfolio_value_start += start_price * holding['shares']
                if portfolio_value_start > 0:
                    current_value = self.analysis_results['total_market_value']
                    portfolio_returns[f'portfolio_{period}d'] = (
                        (current_value - portfolio_value_start) / portfolio_value_start) * 100
            except Exception as e:
                logger.error(f"Error calculating portfolio return for {period} days: {e}")
        return portfolio_returns
    
    def analyze_portfolio(self):
        """Perform comprehensive portfolio analysis."""
        logger.info("Fetching current market data...")
        
        # Get current prices
        tickers = [holding['ticker'] for holding in self.holdings_data]
        current_prices = self.fetch_current_prices(tickers)
        
        # Get S&P 500 benchmark
        sp500_data, sp500_total_return = self.get_sp500_benchmark()
        
        # Calculate portfolio metrics
        portfolio_df = pd.DataFrame(self.holdings_data)
        portfolio_df['current_price'] = portfolio_df['ticker'].map(current_prices)
        portfolio_df['market_value'] = portfolio_df['shares'] * portfolio_df['current_price']
        portfolio_df['cost_basis'] = portfolio_df['shares'] * portfolio_df['avg_price']
        portfolio_df['unrealized_pnl'] = portfolio_df['market_value'] - portfolio_df['cost_basis']
        portfolio_df['unrealized_pnl_pct'] = (portfolio_df['unrealized_pnl'] / portfolio_df['cost_basis']) * 100
        portfolio_df['allocation_pct'] = (portfolio_df['market_value'] / portfolio_df['market_value'].sum()) * 100

        # Add dividend yield and earnings yield
        dividend_yields = []
        earnings_yields = []
        for idx, row in portfolio_df.iterrows():
            ticker = row['ticker']
            try:
                stock = self.ticker_cache.get(ticker) or yf.Ticker(ticker)
                info = stock.info
                dividend_rate = info.get('dividendRate', 0.0)
                trailing_eps = info.get('trailingEps', 0.0)
                price = row['current_price'] if pd.notnull(row['current_price']) else info.get('regularMarketPrice', 0.0)
                dividend_yield = (dividend_rate / price) * 100 if price else 0.0
                earnings_yield = (trailing_eps / price) * 100 if price else 0.0
                dividend_yields.append(dividend_yield)
                earnings_yields.append(earnings_yield)
            except Exception as e:
                logger.error(f"Yield calculation error for {ticker}: {e}")
                dividend_yields.append(0.0)
                earnings_yields.append(0.0)
        portfolio_df['dividend_yield_pct'] = dividend_yields
        portfolio_df['earnings_yield_pct'] = earnings_yields
        
        # Calculate portfolio totals
        total_market_value = portfolio_df['market_value'].sum()
        total_cost_basis = portfolio_df['cost_basis'].sum()
        total_unrealized_pnl = portfolio_df['unrealized_pnl'].sum()
        total_unrealized_pnl_pct = (total_unrealized_pnl / total_cost_basis) * 100 if total_cost_basis > 0 else 0
        
        # Calculate portfolio performance vs S&P 500
        portfolio_performance = self.calculate_portfolio_returns()
        if sp500_data is not None and not sp500_data.empty:
            periods = [30, 90, 180, 365]
            for period in periods:
                if len(sp500_data) >= period:
                    close_now = sp500_data['Close'].iloc[-1]
                    close_then = sp500_data['Close'].iloc[-period]
                    divs = sp500_data['Dividends'].iloc[-period:].sum()
                    sp500_return = ((close_now + divs) / close_then) * 100 - 100
                    portfolio_performance[f'sp500_{period}d'] = sp500_return
        
        self.portfolio_data = portfolio_df
        self.benchmark_data = sp500_data
        
        # Store analysis results
        self.analysis_results = {
            'total_market_value': total_market_value,
            'total_cost_basis': total_cost_basis,
            'total_unrealized_pnl': total_unrealized_pnl,
            'total_unrealized_pnl_pct': total_unrealized_pnl_pct,
            'portfolio_performance': portfolio_performance,
            'holdings_count': len(portfolio_df),
            'top_holdings': portfolio_df.nlargest(5, 'market_value')[['ticker', 'shares', 'market_value', 'allocation_pct']].to_dict('records')
        }
        
        return self.analysis_results

    def compute_deeper_metrics(self, lookback_days=180):
        """Compute volatility, Sharpe (price-only), simple beta vs SPY for the portfolio."""
        if self.portfolio_data is None:
            return {}
        tickers = self.portfolio_data['ticker'].tolist()
        weights = (self.portfolio_data['market_value'] / self.portfolio_data['market_value'].sum()).values
        end = datetime.now()
        start = end - timedelta(days=lookback_days)
        price_panel = {}
        for t in tickers + ['SPY']:
            try:
                hist = yf.download(t, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=True)
                if not hist.empty:
                    price_panel[t] = hist['Close']
            except Exception as e:
                logger.error(f"Error downloading data for {t}: {e}")
                continue
        if not price_panel or 'SPY' not in price_panel:
            logger.error("Insufficient data for deeper metrics")
            return {}
        # Align and compute daily returns
        prices_df = pd.DataFrame(price_panel).dropna()
        rets = prices_df.pct_change().dropna()
        if rets.empty:
            logger.error("No valid returns data for deeper metrics")
            return {}
        # Portfolio daily returns as weighted sum
        port_rets = (rets[tickers] * weights).sum(axis=1)
        spy_rets = rets['SPY']
        # Volatility annualized
        vol_annual = port_rets.std() * np.sqrt(252)
        # Sharpe (risk-free ~0)
        sharpe = (port_rets.mean() * 252) / vol_annual if vol_annual != 0 else np.nan
        # Beta via covariance/variance
        cov = np.cov(port_rets, spy_rets)[0,1]
        beta = cov / spy_rets.var() if spy_rets.var() != 0 else np.nan
        return {
            'lookback_days': lookback_days,
            'vol_annual': vol_annual,
            'sharpe': sharpe,
            'beta_vs_spy': beta
        }
    
    def generate_rebalancing_recommendations(self, target_allocation=None, commission_per_trade=0.0):
        """Generate rebalancing recommendations with commission costs."""
        if self.portfolio_data is None:
            logger.error("Please run analyze_portfolio() first")
            return None, 0
        
        # If no target allocation provided, use equal weight
        if target_allocation is None:
            target_allocation = {ticker: 100/len(self.portfolio_data) for ticker in self.portfolio_data['ticker']}
        
        recommendations = []
        total_value = self.portfolio_data['market_value'].sum()
        total_commission = 0
        
        for _, holding in self.portfolio_data.iterrows():
            ticker = holding['ticker']
            current_allocation = holding['allocation_pct']
            target_allocation_pct = target_allocation.get(ticker, 0)
            
            # Calculate target value and shares
            target_value = total_value * (target_allocation_pct / 100)
            target_shares = target_value / holding['current_price'] if pd.notnull(holding['current_price']) else 0
            current_shares = holding['shares']
            
            # Calculate rebalancing action
            shares_to_buy = max(0, target_shares - current_shares)
            shares_to_sell = max(0, current_shares - target_shares)
            
            # Calculate dollar amounts
            buy_value = shares_to_buy * holding['current_price'] if pd.notnull(holding['current_price']) else 0
            sell_value = shares_to_sell * holding['current_price'] if pd.notnull(holding['current_price']) else 0
            
            # Add commission for trades
            commission = commission_per_trade if (shares_to_buy > 0 or shares_to_sell > 0) else 0
            total_commission += commission
            
            recommendations.append({
                'ticker': ticker,
                'current_allocation_pct': round(current_allocation, 2),
                'target_allocation_pct': round(target_allocation_pct, 2),
                'current_shares': current_shares,
                'target_shares': round(target_shares, 2),
                'shares_to_buy': round(shares_to_buy, 2),
                'shares_to_sell': round(shares_to_sell, 2),
                'buy_value': round(buy_value, 2),
                'sell_value': round(sell_value, 2),
                'current_price': round(holding['current_price'], 2) if pd.notnull(holding['current_price']) else 'N/A',
                'unrealized_pnl_pct': round(holding['unrealized_pnl_pct'], 2) if pd.notnull(holding['unrealized_pnl_pct']) else 'N/A',
                'commission': commission
            })
        
        return pd.DataFrame(recommendations), total_commission
    
    def compare_to_market(self):
        """Compare portfolio performance to S&P 500."""
        if self.analysis_results is None:
            logger.error("Please run analyze_portfolio() first")
            return None
        
        comparison = {
            'portfolio_total_return': self.analysis_results['total_unrealized_pnl_pct'],
            'portfolio_value': self.analysis_results['total_market_value'],
            'benchmark_performance': self.analysis_results['portfolio_performance']
        }
        
        return comparison
    
    def plot_allocation(self):
        """Plot portfolio allocation as a pie chart."""
        if plt is None:
            logger.error("Matplotlib not installed. Install with: pip install matplotlib")
            return
        
        if self.portfolio_data is None:
            logger.error("Please run analyze_portfolio() first")
            return
        
        plt.figure(figsize=(10, 6))
        plt.pie(self.portfolio_data['allocation_pct'], labels=self.portfolio_data['ticker'], autopct='%1.1f%%')
        plt.title('Portfolio Allocation')
        plt.show()
    
    def export_report(self, filename='portfolio_report.csv'):
        """Export portfolio analysis to CSV."""
        if self.portfolio_data is None:
            logger.error("Please run analyze_portfolio() first")
            return
        
        export_cols = ['ticker', 'shares', 'current_price', 'market_value', 'allocation_pct',
                      'dividend_yield_pct', 'earnings_yield_pct', 'avg_price', 'cost_basis',
                      'unrealized_pnl', 'unrealized_pnl_pct']
        df_export = self.portfolio_data.copy()
        df_export = df_export[export_cols]
        df_export.to_csv(filename, index=False)
        logger.info(f"Report exported to {filename}")
    
    def print_analysis_report(self):
        """Print comprehensive analysis report."""
        if self.analysis_results is None:
            logger.error("Please run analyze_portfolio() first")
            return
        
        print("=" * 80)
        print("PORTFOLIO ANALYSIS REPORT")
        print("=" * 80)
        print(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # Portfolio Summary
        print("PORTFOLIO SUMMARY")
        print("-" * 40)
        print(f"Total Market Value: ${self.analysis_results['total_market_value']:,.2f}")
        print(f"Total Cost Basis: ${self.analysis_results['total_cost_basis']:,.2f}")
        print(f"Total Unrealized P&L: ${self.analysis_results['total_unrealized_pnl']:,.2f}")
        print(f"Total Return: {self.analysis_results['total_unrealized_pnl_pct']:.2f}%")
        print(f"Number of Holdings: {self.analysis_results['holdings_count']}")
        print()
        
        # Top Holdings
        print("TOP 5 HOLDINGS BY VALUE")
        print("-" * 40)
        for i, holding in enumerate(self.analysis_results['top_holdings'], 1):
            print(f"{i}. {holding['ticker']}: {holding['shares']} shares @ ${holding['market_value']:,.2f} ({holding['allocation_pct']:.1f}%)")
        print()
        
        # Detailed Holdings Table
        print("DETAILED HOLDINGS")
        print("-" * 80)
        display_cols = [
            'ticker', 'shares', 'avg_price', 'current_price', 'market_value',
            'unrealized_pnl', 'unrealized_pnl_pct', 'allocation_pct',
            'dividend_yield_pct', 'earnings_yield_pct'
        ]
        display_df = self.portfolio_data[display_cols].copy()
        display_df.columns = [
            'Ticker', 'Shares', 'Avg Price', 'Current Price', 'Market Value',
            'Unrealized P&L', 'Return %', 'Allocation %',
            'Dividend Yield %', 'Earnings Yield %'
        ]
        
        # Format numbers
        for col in ['Avg Price', 'Current Price', 'Market Value', 'Unrealized P&L']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else 'N/A')
        for col in ['Return %', 'Allocation %']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.1f}" if pd.notnull(x) else 'N/A')
        
        print(display_df.to_string(index=False))
        print()
        
        # Market Comparison
        if self.analysis_results['portfolio_performance']:
            print("MARKET COMPARISON (S&P 500)")
            print("-" * 40)
            for period, return_pct in self.analysis_results['portfolio_performance'].items():
                period_name = period.replace('sp500_', '').replace('portfolio_', '').replace('d', ' days')
                sp500_return = self.analysis_results['portfolio_performance'].get(f'sp500_{period.replace('portfolio_', '')}', 'N/A')
                print(f"{period_name}: Portfolio: {return_pct:.2f}% (S&P 500: {sp500_return:.2f}%)" if sp500_return != 'N/A' else f"{period_name}: Portfolio: {return_pct:.2f}%")
            print()

    def print_rebalancing_report(self, target_allocation=None, commission_per_trade=0.0):
        """Print rebalancing recommendations."""
        recommendations, total_commission = self.generate_rebalancing_recommendations(target_allocation, commission_per_trade)
        if recommendations is None:
            return
        
        print("=" * 80)
        print("REBALANCING RECOMMENDATIONS")
        print("=" * 80)
        
        # Summary of actions needed
        total_buy_value = recommendations['buy_value'].sum()
        total_sell_value = recommendations['sell_value'].sum()
        net_action = total_buy_value - total_sell_value
        
        print("REBALANCING SUMMARY")
        print("-" * 40)
        print(f"Total Value to Buy: ${total_buy_value:,.2f}")
        print(f"Total Value to Sell: ${total_sell_value:,.2f}")
        print(f"Net Action Required: ${net_action:,.2f}")
        print(f"Total Commission Costs: ${total_commission:,.2f}")
        print()
        
        # Detailed recommendations
        print("DETAILED RECOMMENDATIONS")
        print("-" * 80)
        
        # Filter for actions needed
        buy_actions = recommendations[recommendations['shares_to_buy'] > 0]
        sell_actions = recommendations[recommendations['shares_to_sell'] > 0]
        
        if not sell_actions.empty:
            print("STOCKS TO SELL:")
            print("-" * 20)
            for _, action in sell_actions.iterrows():
                print(f"{action['ticker']}: Sell {action['shares_to_sell']:.0f} shares @ ${action['current_price']:.2f} = ${action['sell_value']:,.2f} (Commission: ${action['commission']:.2f})")
            print()
        
        if not buy_actions.empty:
            print("STOCKS TO BUY:")
            print("-" * 20)
            for _, action in buy_actions.iterrows():
                print(f"{action['ticker']}: Buy {action['shares_to_buy']:.0f} shares @ ${action['current_price']:.2f} = ${action['buy_value']:,.2f} (Commission: ${action['commission']:.2f})")
            print()
        
        # Show allocation changes
        print("ALLOCATION CHANGES")
        print("-" * 40)
        for _, rec in recommendations.iterrows():
            if abs(rec['current_allocation_pct'] - rec['target_allocation_pct']) > 0.1:
                change = rec['target_allocation_pct'] - rec['current_allocation_pct']
                print(f"{rec['ticker']}: {rec['current_allocation_pct']:.1f}% -> {rec['target_allocation_pct']:.1f}% ({change:+.1f}%)")

def extract_ocr_text(pdf_path, page_num, debug=False):
    """Extract text from a PDF page using OCR with improved configuration for financial data."""
    if not (pytesseract and convert_from_path):
        logger.error("OCR requires pytesseract and pdf2image. Install with: pip install pytesseract pdf2image")
        logger.error("Ensure Poppler and Tesseract are installed and set POPPLER_PATH/TESSERACT_PATH environment variables.")
        return ""
    
    try:
        poppler_path = os.environ.get('POPPLER_PATH')
        tess_cmd = os.environ.get('TESSERACT_PATH')
        if tess_cmd:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
        images = convert_from_path(pdf_path, dpi=300, first_page=page_num, last_page=page_num, poppler_path=poppler_path)
        ocr_text = []
        
        for img in images:
            try:
                # Try multiple OCR configurations for better financial data extraction
                configs = [
                    # Configuration 1: Optimized for financial tables
                    r"--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-$,():/",
                    # Configuration 2: More permissive for mixed content
                    r"--oem 3 --psm 4 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-$,():/ ",
                    # Configuration 3: Single column text
                    r"--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-$,():/",
                    # Configuration 4: Single word (fallback)
                    r"--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-$,():/"
                ]
                
                best_text = ""
                for config in configs:
                    try:
                        txt = pytesseract.image_to_string(img, config=config, lang='eng')
                        if len(txt.strip()) > len(best_text.strip()):
                            best_text = txt
                    except Exception:
                        continue
                
                if best_text.strip():
                    ocr_text.append(best_text)
                    if debug:
                        logger.debug(f"OCR extracted {len(best_text)} characters from page {page_num}")
                        
            except Exception as e:
                logger.error(f"OCR failed for page {page_num} image: {e}")
        
        text = "\n".join(ocr_text) if ocr_text else ""
        
        if debug and text:
            try:
                dump_dir = os.path.join(os.path.dirname(pdf_path), 'pdf_text_dumps')
                os.makedirs(dump_dir, exist_ok=True)
                with open(os.path.join(dump_dir, f'page_{page_num:03d}.txt'), 'w', encoding='utf-8') as f:
                    f.write(text)
                logger.debug(f"OCR text dumped to {dump_dir}/page_{page_num:03d}.txt")
            except Exception as e:
                logger.error(f"Failed to dump OCR text for page {page_num}: {e}")
        
        return text
    except Exception as e:
        logger.error(f"OCR error on page {page_num}: {e}")
        return ""

def parse_holding_line(line, debug=False):
    """Parse a single line to extract holding information."""
    line_clean = ' '.join(line.split())
    
    # Enhanced patterns for better Robinhood PDF extraction
    patterns = [
        # Basic pattern: TICKER SHARES PRICE
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+([\d,.]+(?:\.\d+)?)\s+\$?([\d,.]+(?:\.\d+)?)\b',
        
        # Pattern with labels: TICKER Quantity/Shares/Units AMOUNT Avg Cost/Price AMOUNT
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+(?:Quantity|Shares|Units|Qty)\s+([\d,.]+(?:\.\d+)?)\s+(?:Avg\.?\s*Cost|Price|Average\s*Price|Cost/Share|Avg\.?\s*Price)\s*\$?([\d,.]+(?:\.\d+)?)\b',
        
        # Pattern with Cost Basis: TICKER SHARES Cost Basis TOTAL
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+([\d,.]+(?:\.\d+)?)\s+(?:Cost\s*Basis|Total\s*Cost)\s*\$?([\d,.]+(?:\.\d+)?)\b',
        
        # Transaction pattern: TICKER Cash/Margin Buy/Sell DATE SHARES PRICE FEE
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+(?:Cash|Margin)?\s*(Buy|Sell)\s+\d{2}/\d{2}/\d{4}\s+([\d,.]+(?:\.\d+)?)\s+\$([\d,.]+(?:\.\d+)?)(?:\s+\$([\d,.]+(?:\.\d+)?))?',
        
        # Robinhood specific patterns
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+(?:Stock|Equity|Security)\s+([\d,.]+(?:\.\d+)?)\s+shares?\s+@\s+\$?([\d,.]+(?:\.\d+)?)',
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+([\d,.]+(?:\.\d+)?)\s+shares?\s+(?:at|@)\s+\$?([\d,.]+(?:\.\d+)?)',
        
        # Pattern for holdings with market value
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+([\d,.]+(?:\.\d+)?)\s+\$?([\d,.]+(?:\.\d+)?)\s+\$?([\d,.]+(?:\.\d+)?)\s*$',
        
        # Pattern for fractional shares
        r'^([A-Z][A-Z0-9.\-]{0,11})\s+([\d,]+\.\d+)\s+\$?([\d,.]+(?:\.\d+)?)\b',
        
        # Pattern with company names (less reliable but catches more)
        r'^([A-Z][A-Z0-9.\-]{1,5})\s+(?:[A-Za-z\s]{5,30})?\s+([\d,.]+(?:\.\d+)?)\s+\$?([\d,.]+(?:\.\d+)?)\b'
    ]
    
    for pattern_idx, pattern in enumerate(patterns):
        m = re.match(pattern, line_clean, re.IGNORECASE)
        if m:
            ticker = m.group(1).upper().replace('.', '-')
            
            # Validate ticker format
            if not re.match(r'^[A-Z0-9.\-]{1,12}$', ticker):
                continue
                
            if 'Buy' in pattern or 'Sell' in pattern:
                # Transaction format
                action = m.group(2).lower()
                qty = float(m.group(3).replace(',', ''))
                price = float(m.group(4).replace(',', ''))
                fee = float(m.group(5).replace(',', '')) if m.group(5) else 0.0
                signed_qty = qty if action == 'buy' else -qty
                if debug:
                    logger.debug(f"Transaction: {ticker} {action} {qty} @ ${price}")
                return ticker, signed_qty, price, fee, 'transaction'
            else:
                # Holding format
                shares = float(m.group(2).replace(',', ''))
                avg_price = float(m.group(3).replace(',', ''))
                
                # Handle cost basis patterns
                if 'Cost Basis' in pattern or 'Total Cost' in pattern:
                    avg_price = avg_price / shares if shares > 0 else 0
                
                # Validate reasonable values
                if shares > 0 and 0.01 <= avg_price <= 100000:  # Reasonable price range
                    if debug:
                        logger.debug(f"Holding: {ticker} {shares} shares @ ${avg_price:.2f}")
                    return ticker, shares, avg_price, 0.0, 'holding'
    
    return None, None, None, None, None

def extract_holdings_from_pdf(pdf_path, debug=False):
    """Extract holdings from a Robinhood PDF using pdfplumber or PyPDF2 fallback."""
    if debug:
        logger.setLevel(logging.DEBUG)
    holdings = []
    trades_agg = {}  # ticker -> {shares_sum, cost_sum, fee_sum}
    
    if not os.path.isfile(pdf_path):
        logger.error(f"File '{pdf_path}' does not exist")
        return []
    
    # Try pdfplumber
    if pdfplumber:
        try:
            logger.info(f"Parsing PDF with pdfplumber: {pdf_path}")
            with pdfplumber.open(pdf_path) as pdf:
                logger.info(f"PDF has {len(pdf.pages)} pages")
                for page_num, page in enumerate(pdf.pages, 1):
                    logger.debug(f"Processing page {page_num}")
                    page_extracted = False
                    
                    # Table extraction
                    try:
                        tables = page.extract_tables() or []
                        logger.debug(f"Found {len(tables)} table(s) on page {page_num}")
                        for table_idx, table in enumerate(tables):
                            if not table or len(table) < 2:
                                logger.debug(f"Table {table_idx} is empty or too small")
                                continue
                            headers = [(h or '').strip().lower() for h in table[0]]
                            logger.debug(f"Table {table_idx} headers: {headers}")
                            
                            # Enhanced column detection for various Robinhood table formats
                            ticker_cols = [i for i, h in enumerate(headers) if any(k in h for k in [
                                'ticker', 'symbol', 'instrument', 'stock', 'name', 'security', 'company', 'equity'
                            ])]
                            shares_cols = [i for i, h in enumerate(headers) if any(k in h for k in [
                                'share', 'quantity', 'qty', 'units', 'amount', 'position', 'holding'
                            ])]
                            price_cols = [i for i, h in enumerate(headers) if any(k in h for k in [
                                'avg', 'average', 'cost', 'price', 'basis', 'per share', 'unit price', 'purchase'
                            ])]
                            
                            # If no specific columns found, try to infer from position (common Robinhood formats)
                            if not ticker_cols and len(headers) >= 3:
                                # Common format: Symbol, Shares, Price
                                ticker_cols = [0]  # First column usually ticker
                                shares_cols = [1]  # Second column usually shares
                                price_cols = [2]   # Third column usually price
                                logger.debug(f"Inferred column positions: ticker={ticker_cols}, shares={shares_cols}, price={price_cols}")
                            
                            if not (ticker_cols and shares_cols and price_cols):
                                logger.debug(f"Table {table_idx} lacks required columns")
                                continue
                            
                            ticker_idx, shares_idx, price_idx = ticker_cols[0], shares_cols[0], price_cols[0]
                            
                            for row_idx, row in enumerate(table[1:], 1):
                                if len(row) <= max(ticker_idx, shares_idx, price_idx):
                                    logger.debug(f"Row {row_idx} in table {table_idx} is too short: {row}")
                                    continue
                                ticker = (row[ticker_idx] or '').upper().strip()
                                if not re.match(r'^[A-Z0-9.\-]{1,12}$', ticker):
                                    logger.debug(f"Invalid ticker in row {row_idx}: {ticker}")
                                    continue
                                shares_str = row[shares_idx] or ''
                                avg_str = row[price_idx] or ''
                                
                                try:
                                    shares = float(str(shares_str).replace(',', '').replace('−', '-').replace('$', ''))
                                    avg_price = float(str(avg_str).replace('$', '').replace(',', '').replace('−', '-'))
                                    ticker = ticker.replace('.', '-')
                                    if shares > 0 and avg_price > 0:
                                        holdings.append({'ticker': ticker, 'shares': shares, 'avg_price': avg_price})
                                        page_extracted = True
                                        logger.debug(f"Extracted holding: {ticker}, {shares} shares, ${avg_price}")
                                except (ValueError, TypeError) as e:
                                    logger.debug(f"Error parsing row {row_idx} in table {table_idx}: {row}, error: {e}")
                    except Exception as e:
                        logger.error(f"Table extraction error on page {page_num}: {e}")
                    
                    # Text-based parsing
                    if not page_extracted:
                        try:
                            text = page.extract_text() or ''
                            if len(text.strip()) < 50:
                                logger.debug("Text too short, attempting OCR...")
                                text = extract_ocr_text(pdf_path, page_num, debug)
                            for line in text.splitlines():
                                ticker, shares, price, fee, data_type = parse_holding_line(line, debug)
                                if ticker and data_type:
                                    if data_type == 'transaction':
                                        entry = trades_agg.get(ticker, {'shares_sum': 0.0, 'cost_sum': 0.0, 'fee_sum': 0.0})
                                        entry['shares_sum'] += shares
                                        entry['cost_sum'] += shares * price if shares > 0 else shares * price
                                        entry['fee_sum'] += fee
                                        trades_agg[ticker] = entry
                                    elif data_type == 'holding':
                                        holdings.append({'ticker': ticker, 'shares': shares, 'avg_price': price})
                                        page_extracted = True
                        except Exception as e:
                            logger.error(f"Text extraction error on page {page_num}: {e}")
        except Exception as e:
            logger.error(f"pdfplumber failed: {e}")
    
    # Fallback to PyPDF2
    if not holdings and PyPDF2:
        try:
            logger.info(f"Parsing PDF with PyPDF2: {pdf_path}")
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(reader.pages, 1):
                    logger.debug(f"Processing page {page_num}")
                    try:
                        text = page.extract_text() or ''
                        if len(text.strip()) < 50:
                            logger.debug("Text too short, attempting OCR...")
                            text = extract_ocr_text(pdf_path, page_num, debug)
                        for line in text.splitlines():
                            ticker, shares, price, fee, data_type = parse_holding_line(line, debug)
                            if ticker and data_type:
                                if data_type == 'transaction':
                                    entry = trades_agg.get(ticker, {'shares_sum': 0.0, 'cost_sum': 0.0, 'fee_sum': 0.0})
                                    entry['shares_sum'] += shares
                                    entry['cost_sum'] += shares * price if shares > 0 else shares * price
                                    entry['fee_sum'] += fee
                                    trades_agg[ticker] = entry
                                elif data_type == 'holding':
                                    holdings.append({'ticker': ticker, 'shares': shares, 'avg_price': price})
                                    logger.debug(f"Extracted holding from PyPDF2: {ticker}, {shares} shares, ${avg_price}")
                    except Exception as e:
                        logger.error(f"PyPDF2 page {page_num} error: {e}")
        except Exception as e:
            logger.error(f"PyPDF2 failed: {e}")
    
    # Convert trades to holdings
    if not holdings and trades_agg:
        for tkr, vals in trades_agg.items():
            if vals['shares_sum'] > 0:
                avg_cost = (vals['cost_sum'] + vals['fee_sum']) / vals['shares_sum'] if vals['shares_sum'] != 0 else 0.0
                if avg_cost > 0:
                    holdings.append({'ticker': tkr, 'shares': vals['shares_sum'], 'avg_price': avg_cost})
        if holdings:
            logger.info(f"Built {len(holdings)} holdings from transactions")
    
    # Clean and validate
    if holdings:
        df = pd.DataFrame(holdings)
        df = df.drop_duplicates(subset=['ticker']).dropna()
        df = df[df['shares'] > 0]
        df = df[df['avg_price'] > 0]
        holdings = df.to_dict('records')
        logger.info(f"After cleaning, {len(holdings)} valid holdings")
        if debug:
            logger.info("Extracted holdings:")
            for holding in holdings:
                logger.info(f"  {holding['ticker']}: {holding['shares']} shares @ ${holding['avg_price']:.2f}")
    else:
        logger.error("No holdings extracted. Verify PDF format.")
        if debug:
            logger.error("Debug suggestions:")
            logger.error("1. Try running with --debug flag for detailed extraction logs")
            logger.error("2. Check if PDF contains readable text (not just images)")
            logger.error("3. Verify PDF is a Robinhood holdings/statement document")
            logger.error("4. Ensure OCR dependencies are properly installed")
        if not pdfplumber and not PyPDF2:
            logger.error("Install pdfplumber or PyPDF2: pip install pdfplumber PyPDF2")
        if not pytesseract or not convert_from_path:
            logger.error("For OCR support, install: pip install pytesseract pdf2image")
            logger.error("Also install Tesseract OCR and Poppler utilities")
    
    return holdings

def load_holdings_from_csv(csv_path):
    """Load holdings from a CSV file."""
    try:
        df = pd.read_csv(csv_path)
        required_cols = {'ticker', 'shares', 'avg_price'}
        if not required_cols.issubset(set(map(str.lower, df.columns))):
            logger.error(f"CSV must contain columns: {required_cols}")
            return []
        # Normalize column names
        df = df.rename(columns={c: c.lower() for c in df.columns})
        df['ticker'] = df['ticker'].str.upper().str.replace('.', '-', regex=False)
        df = df[df['shares'] > 0]
        df = df[df['avg_price'] > 0]
        df = df.dropna()
        return [{'ticker': row['ticker'], 'shares': float(row['shares']), 'avg_price': float(row['avg_price'])} 
                for _, row in df.iterrows()]
    except Exception as e:
        logger.error(f"Error reading CSV '{csv_path}': {e}")
        return []

def manual_input_holdings():
    """Manually input holdings data with validation."""
    holdings = []
    print("Enter holdings (type 'done' to finish):")
    while True:
        ticker = input("Ticker: ").upper().strip()
        if ticker.lower() == 'done':
            break
        if not re.match(r'^[A-Z0-9.\-]{1,12}$', ticker):
            print("Invalid ticker. Use 1-12 alphanumeric characters, dots, or hyphens.")
            continue
        try:
            shares = float(input("Number of shares: "))
            avg_price = float(input("Average price: "))
            if shares > 0 and avg_price > 0:
                holdings.append({'ticker': ticker.replace('.', '-'), 'shares': shares, 'avg_price': avg_price})
            else:
                print("Shares and price must be positive.")
        except ValueError:
            print("Invalid input. Shares and price must be numbers.")
    return holdings

def check_dependencies():
    """Check for optional dependencies and provide installation instructions."""
    missing = []
    if not pdfplumber:
        missing.append("pdfplumber")
    if not PyPDF2:
        missing.append("PyPDF2")
    if not pytesseract:
        missing.append("pytesseract")
    if not convert_from_path:
        missing.append("pdf2image")
    if not plt:
        missing.append("matplotlib")
    if missing:
        logger.warning(f"Missing dependencies: {', '.join(missing)}. Install with: pip install {' '.join(missing)}")
        if 'pytesseract' in missing or 'pdf2image' in missing:
            logger.warning("For OCR, install Poppler and Tesseract, and set POPPLER_PATH/TESSERACT_PATH environment variables.")
            logger.warning("Example (Windows): set POPPLER_PATH=C:\\path\\to\\poppler\\bin")
            logger.warning("Example (Unix): export POPPLER_PATH=/path/to/poppler/bin")

def main():
    """CLI entry point for portfolio analysis."""
    check_dependencies()
    parser = argparse.ArgumentParser(description="Portfolio analysis and rebalancing tool")
    parser.add_argument('--pdf', type=str, default=None, help='Path to holdings PDF (e.g., Robinhood statement)')
    parser.add_argument('--csv', type=str, default=None, help='Path to holdings CSV (columns: ticker,shares,avg_price)')
    parser.add_argument('--commission', type=float, default=0.0, help='Commission cost per trade ($)')
    parser.add_argument('--targets', type=str, default=None, help='Path to target allocations (CSV: ticker,target_pct; or JSON: {ticker: percent})')
    parser.add_argument('--lookback', type=int, default=180, help='Days for deeper analysis (volatility, beta)')
    parser.add_argument('--debug', action='store_true', help='Enable verbose debug output')
    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)
    
    holdings = []
    
    # Validate file inputs
    if args.pdf:
        if not args.pdf.lower().endswith('.pdf'):
            logger.error(f"'{args.pdf}' is not a PDF file")
            sys.exit(1)
        args.pdf = os.path.abspath(args.pdf.strip().strip('"'))
        logger.info(f"Parsing holdings from PDF: {args.pdf}")
        holdings = extract_holdings_from_pdf(args.pdf, debug=args.debug)
    
    if not holdings and args.csv:
        if not args.csv.lower().endswith('.csv'):
            logger.error(f"'{args.csv}' is not a CSV file")
            sys.exit(1)
        args.csv = os.path.abspath(args.csv.strip().strip('"'))
        logger.info(f"Parsing holdings from CSV: {args.csv}")
        holdings = load_holdings_from_csv(args.csv)
    
    # Interactive input
    if not holdings:
        logger.info("No holdings provided or extracted.")
        while True:
            choice = input("Enter 'pdf', 'csv', or 'manual' to input holdings: ").lower().strip()
            if choice in ['pdf', 'csv', 'manual']:
                break
            print("Invalid choice. Try 'pdf', 'csv', or 'manual'.")
        if choice == 'pdf':
            pdf_path = input("Enter full path to your holdings PDF: ").strip().strip('"')
            pdf_path = os.path.abspath(pdf_path)
            if os.path.isfile(pdf_path) and pdf_path.lower().endswith('.pdf'):
                holdings = extract_holdings_from_pdf(pdf_path, debug=args.debug)
            else:
                logger.error(f"Invalid PDF path: {pdf_path}")
                sys.exit(1)
        elif choice == 'csv':
            csv_path = input("Enter full path to your holdings CSV: ").strip().strip('"')
            csv_path = os.path.abspath(csv_path)
            if os.path.isfile(csv_path) and csv_path.lower().endswith('.csv'):
                holdings = load_holdings_from_csv(csv_path)
            else:
                logger.error(f"Invalid CSV path: {csv_path}")
                sys.exit(1)
        else:
            holdings = manual_input_holdings()
    
    if not holdings:
        logger.error("No valid holdings data. Exiting.")
        sys.exit(1)
    
    # Initialize and analyze portfolio
    analyzer = PortfolioAnalyzer(holdings)
    analyzer.analyze_portfolio()
    analyzer.print_analysis_report()
    
    # Plot allocation with confirmation
    if plt and input("Generate allocation pie chart? (y/n): ").lower().strip() == 'y':
        try:
            analyzer.plot_allocation()
        except Exception as e:
            logger.error(f"Failed to generate plot: {e}")
    
    analyzer.export_report()
    
    # Deeper metrics
    deeper = analyzer.compute_deeper_metrics(lookback_days=args.lookback)
    if deeper:
        print("\nDEEPER ANALYSIS")
        print("-" * 40)
        print(f"Lookback (days): {deeper['lookback_days']}")
        print(f"Annualized Volatility: {deeper['vol_annual']:.4f}")
        print(f"Sharpe (approx): {deeper['sharpe']:.2f}")
        print(f"Beta vs SPY: {deeper['beta_vs_spy']:.2f}")
    
    # Rebalancing
    print("\n" + "=" * 80)
    print("REBALANCING OPTIONS")
    print("=" * 80)
    
    print("OPTION 1: EQUAL WEIGHT REBALANCING")
    print("-" * 40)
    analyzer.print_rebalancing_report(commission_per_trade=args.commission)
    
    print("\nOPTION 2: CUSTOM TARGET ALLOCATION")
    print("-" * 40)
    if args.targets:
        targets_path = os.path.abspath(args.targets.strip().strip('"'))
        targets = None
        if os.path.isfile(targets_path):
            try:
                if targets_path.lower().endswith('.csv'):
                    tdf = pd.read_csv(targets_path)
                    cols = {c.lower(): c for c in tdf.columns}
                    ticker_col = cols.get('ticker')
                    pct_col = cols.get('target_pct')
                    if not ticker_col or not pct_col:
                        raise ValueError("CSV must have columns: ticker,target_pct")
                    tdf = tdf.rename(columns={ticker_col: 'ticker', pct_col: 'target_pct'})
                    tdf['ticker'] = tdf['ticker'].str.upper().str.replace('.', '-', regex=False)
                    tdf = tdf[tdf['target_pct'] >= 0]
                    targets = {row['ticker']: float(row['target_pct']) for _, row in tdf.iterrows()}
                elif targets_path.lower().endswith('.json'):
                    import json
                    with open(targets_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    targets = {k.upper().replace('.','-'): float(v) for k,v in data.items() if float(v) >= 0}
                else:
                    logger.error(f"Unsupported file format: {targets_path}")
            except Exception as e:
                logger.error(f"Failed to load targets from {targets_path}: {e}")
        else:
            try:
                import json
                inline = args.targets.replace("'", '"')
                data = json.loads(inline)
                targets = {k.upper().replace('.','-'): float(v) for k,v in data.items() if float(v) >= 0}
            except Exception as e:
                logger.error(f"Failed to parse --targets: {e}")
        
        if targets:
            total = sum(targets.values())
            if total == 0:
                logger.error("Targets sum to 0; skipping custom allocation.")
            else:
                if abs(total - 100.0) > 0.01:
                    logger.warning(f"Targets sum to {total:.2f}%. Normalizing to 100%.")
                norm_targets = {t: (p/total)*100.0 for t,p in targets.items()}
                in_port = set(analyzer.portfolio_data['ticker'].tolist())
                norm_targets = {t: round(p, 6) for t,p in norm_targets.items() if t in in_port}
                missing = in_port - set(norm_targets.keys())
                if missing:
                    remaining = max(0.0, 100.0 - sum(norm_targets.values()))
                    if remaining > 0 and len(missing) > 0:
                        add_each = remaining / len(missing)
                        for t in missing:
                            norm_targets[t] = add_each
                logger.info("Applying custom target allocation")
                analyzer.print_rebalancing_report(target_allocation=norm_targets, commission_per_trade=args.commission)
        else:
            logger.error("No valid --targets provided. Skipping custom allocation.")
    else:
        logger.info("Provide --targets (CSV/JSON path or inline JSON) for custom weights.")

if __name__ == "__main__":
    main()