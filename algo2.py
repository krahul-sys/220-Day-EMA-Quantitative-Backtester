import os
import glob
import pandas as pd
import numpy as np
import yfinance as yf

# --- 1. SETUP PATHS AND CONFIGURATION ---
data_dir = r"C:\Users\Rahul K\Desktop\220_EMA"
STARTING_CAPITAL = 100000.0
MAX_POSITION_ALLOCATION = 10000.0  # Max $10k per stock (10% max)
MAX_POSITIONS = int(STARTING_CAPITAL / MAX_POSITION_ALLOCATION) # 10 positions
TRANSACTION_COST = 0.001  # 0.1% fee on each side

# --- EXPERIMENT CONTROLS (keep all False for the unfiltered baseline) ---
ENABLE_MARKET_REGIME = False  # QQQ close must be above its 200-day SMA
ENABLE_EARNINGS_FILTER = True  # Skip entries with earnings in the next 5 trading days
ENABLE_RVOL_FILTER = False  # Breakout-day volume / prior 50-day average volume > 1.2
EARNINGS_LOOKAHEAD_DAYS = 5
RVOL_THRESHOLD = 1.2
RESULTS_DIR = os.path.join(data_dir, "backtest_results")

# Strictly enforce backtesting execution start window
BACKTEST_START_DATE = pd.to_datetime("2015-01-01")

# --- 2. LOAD AND PREPROCESS DATA ---
csv_files = glob.glob(os.path.join(data_dir, "*_daily.csv"))

all_stocks_data = {}
all_dates = set()

print("Processing historical stock data files...")
for file_path in csv_files:
    symbol = os.path.basename(file_path).replace("_daily.csv", "")
    
    # Read the file dynamically to catch any multi-row headers
    df = pd.read_csv(file_path, header=None)
    
    # Clean up multi-row headers by scanning for the row containing core keywords
    header_row_idx = 0
    for idx, row in df.head(5).iterrows():
        row_str = row.astype(str).str.lower().values
        if any('close' in s or 'adj close' in s for s in row_str):
            header_row_idx = idx
            break
            
    # Re-read using the correct header row
    df = pd.read_csv(file_path, header=header_row_idx)
    
    # Clean up column names (remove multi-index artifacts or text suffixes)
    df.columns = [str(c).split('.')[0].strip() for c in df.columns]
    df.columns = [str(c).replace("['", "").replace("']", "").split("',")[0].strip() for c in df.columns]
    
    # Handle the date column identifier
    date_col = None
    for col in df.columns:
        # yfinance multi-level CSV exports label the first (date) column "Price".
        if 'date' in col.lower() or col in ('Unnamed: 0', 'Price'):
            date_col = col
            break
            
    if date_col:
        df.rename(columns={date_col: 'Date'}, inplace=True)
        df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d', errors='coerce')
        df.dropna(subset=['Date'], inplace=True)
        df.set_index('Date', inplace=True)
    else:
        # Fallback if first column has no header name but holds the index dates
        df.index = pd.to_datetime(df.index, errors='coerce')
        df = df[df.index.notna()]
        df.index.name = 'Date'
        
    df.sort_index(inplace=True)
    
    # Map standard column options flexibly
    rename_dict = {}
    for col in df.columns:
        c_low = col.lower()
        if 'adj' in c_low: rename_dict[col] = 'Adj Close'
        elif 'close' in c_low and 'adj' not in c_low: rename_dict[col] = 'Close'
        elif 'open' in c_low: rename_dict[col] = 'Open'
        elif 'high' in c_low: rename_dict[col] = 'High'
        elif 'low' in c_low: rename_dict[col] = 'Low'
    df.rename(columns={k: v for k, v in rename_dict.items() if v not in df.columns}, inplace=True)
    
    # Ensure all crucial price columns are strictly numeric types
    columns_to_convert = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    for col in columns_to_convert:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    df.dropna(subset=['Close', 'Low', 'High'], inplace=True)
    
    # Verify that the dataset has enough historical depth
    if len(df) < 252:
        continue
        
    close_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    
    # Technical Indicators 
    df['SMA_50'] = df[close_col].rolling(window=50).mean()
    df['SMA_150'] = df[close_col].rolling(window=150).mean()
    df['EMA_220'] = df[close_col].ewm(span=220, adjust=False).mean()
    
    # 52-Week Low & High parameters
    df['Low_52wk'] = df['Low'].rolling(window=252).min()
    df['High_52wk_prev'] = df[close_col].shift(1).rolling(window=252).max()
    
    # Verification condition for 90 days EMA dip tracking
    df['Dipped_Below_EMA'] = (df['Low'] < df['EMA_220']).astype(int)
    df['Dipped_Past_90d'] = df['Dipped_Below_EMA'].rolling(window=90).max() > 0

    # Exclude the breakout day from the normal-volume reference window.
    if 'Volume' in df.columns:
        df['Avg_Volume_50_Prev'] = df['Volume'].shift(1).rolling(window=50).mean()
        df['RVOL'] = df['Volume'] / df['Avg_Volume_50_Prev']
    
    all_stocks_data[symbol] = df
    
    # Only gather global dates that fall within the backtesting execution window
    valid_dates = df.index[df.index >= BACKTEST_START_DATE].tolist()
    all_dates.update(valid_dates)

# Sort all global timeline dates chronologically
sorted_dates = sorted(list(all_dates))


def load_qqq_regime() -> pd.Series:
    """Return True on dates where QQQ closed above its 200-day SMA."""
    qqq = yf.download(
        "QQQ", start="2013-01-01", interval="1d", auto_adjust=False,
        progress=False, threads=False,
    )
    if qqq.empty:
        raise RuntimeError("QQQ data could not be downloaded for the market-regime test.")
    if isinstance(qqq.columns, pd.MultiIndex):
        qqq.columns = qqq.columns.get_level_values(0)
    qqq["SMA_200"] = qqq["Close"].rolling(200).mean()
    return (qqq["Close"] > qqq["SMA_200"])


def load_earnings_dates(symbols: list[str]) -> dict[str, set[pd.Timestamp]]:
    """Download historical announced earnings dates for the event-risk test."""
    schedule = {}
    print("Downloading historical earnings calendars for the earnings-filter test...")
    for symbol in symbols:
        try:
            earnings = yf.Ticker(symbol).get_earnings_dates(limit=100)
            if earnings is None or earnings.empty:
                schedule[symbol] = set()
                print(f"  Warning: no earnings dates available for {symbol}; its entries will not be blocked.")
                continue
            dates = pd.DatetimeIndex(earnings.index)
            if dates.tz is not None:
                dates = dates.tz_convert(None)
            schedule[symbol] = set(dates.normalize())
        except Exception as error:
            schedule[symbol] = set()
            print(f"  Warning: earnings dates unavailable for {symbol} ({error}); its entries will not be blocked.")
    return schedule


def experiment_name() -> str:
    enabled = []
    if ENABLE_MARKET_REGIME:
        enabled.append("qqq_regime")
    if ENABLE_EARNINGS_FILTER:
        enabled.append("earnings")
    if ENABLE_RVOL_FILTER:
        enabled.append("rvol")
    return "_plus_".join(enabled) if enabled else "baseline"


qqq_regime = load_qqq_regime() if ENABLE_MARKET_REGIME else None
earnings_dates = load_earnings_dates(list(all_stocks_data)) if ENABLE_EARNINGS_FILTER else {}
os.makedirs(RESULTS_DIR, exist_ok=True)
EXPERIMENT_NAME = experiment_name()

# --- 3. RUN CHRONOLOGICAL DAY-BY-DAY BACKTEST ---
cash = STARTING_CAPITAL
active_positions = {}  
trade_log = []
equity_curve = []

if len(sorted_dates) == 0:
    print("\n[ERROR] Still found 0 active days. Please check that files exist inside C:\\Users\\Rahul K\\Desktop\\220_EMA")
else:
    print(f"\nRunning backtest across {len(sorted_dates)} active trading days (2015 - Present)...")

    for i in range(len(sorted_dates) - 1):  
        current_date = sorted_dates[i]
        next_date = sorted_dates[i + 1]
        
        # A. CHECK EXITS FIRST
        exited_symbols = []
        for symbol, pos in list(active_positions.items()):
            if symbol not in all_stocks_data or current_date not in all_stocks_data[symbol].index:
                continue
                
            day_data = all_stocks_data[symbol].loc[current_date]
            next_day_data = all_stocks_data[symbol].loc[next_date] if next_date in all_stocks_data[symbol].index else None
            
            if next_day_data is None:
                continue
                
            close_price = day_data['Adj Close' if 'Adj Close' in day_data else 'Close']
            ema_220 = day_data['EMA_220']
            
            below_ema = close_price < ema_220
            dropped_15pct = close_price <= (pos['entry_price'] * 0.85)
            
            if below_ema or dropped_15pct:
                exit_price = next_day_data['Open']
                gross_return = pos['shares'] * exit_price
                exit_costs = gross_return * TRANSACTION_COST
                net_return = gross_return - exit_costs
                
                cash += net_return
                pnl = net_return - pos['total_cost']
                
                trade_log.append({
                    'Symbol': symbol,
                    'Type': 'EXIT',
                    'Signal_Date': current_date.strftime('%Y-%m-%d'),
                    'Execution_Date': next_date.strftime('%Y-%m-%d'),
                    'Price': exit_price,
                    'PnL': pnl,
                    'Return_Pct': (pnl / pos['total_cost']) * 100,
                    'Reason': 'Below EMA' if below_ema else '15% Stop Loss'
                })
                exited_symbols.append(symbol)
                
        for symbol in exited_symbols:
            del active_positions[symbol]

        # B. STOCK SELECTION LOGIC FOR ENTRIES
        candidates = []
        market_is_risk_on = True
        if ENABLE_MARKET_REGIME:
            market_is_risk_on = bool(qqq_regime.get(current_date, False))

        # Value active positions at the signal close to calculate portfolio drawdown.
        marked_value = cash
        for held_symbol, pos in active_positions.items():
            held_df = all_stocks_data[held_symbol]
            if current_date in held_df.index:
                held_close = held_df.loc[current_date, 'Adj Close' if 'Adj Close' in held_df.columns else 'Close']
                marked_value += pos['shares'] * held_close
        equity_curve.append({'Date': current_date, 'Equity': marked_value})
        
        for symbol, df in all_stocks_data.items():
            if current_date not in df.index or symbol in active_positions:
                continue
                
            row = df.loc[current_date]
            next_day_df = df.loc[next_date] if next_date in df.index else None
            
            if next_day_df is None or pd.isna(row['High_52wk_prev']) or pd.isna(row['Low_52wk']):
                continue
                
            close_price = row['Adj Close' if 'Adj Close' in row else 'Close']
            
            c1 = row['SMA_150'] > row['EMA_220']
            c2 = close_price > row['SMA_50']
            c3 = row['SMA_50'] > row['SMA_150']
            c4 = close_price > (1.25 * row['Low_52wk'])
            c5 = row['Dipped_Past_90d']
            c6 = close_price > row['High_52wk_prev']
            c7 = (not ENABLE_RVOL_FILTER) or (
                'RVOL' in row.index and pd.notna(row['RVOL']) and row['RVOL'] > RVOL_THRESHOLD
            )

            # Earnings on the next five trading dates (including tomorrow) block a new entry.
            earnings_clear = True
            if ENABLE_EARNINGS_FILTER:
                lookahead_date = sorted_dates[min(i + EARNINGS_LOOKAHEAD_DAYS, len(sorted_dates) - 1)]
                earnings_clear = not any(
                    current_date < date <= lookahead_date
                    for date in earnings_dates.get(symbol, set())
                )
            
            if market_is_risk_on and earnings_clear and c1 and c2 and c3 and c4 and c5 and c6 and c7:
                candidates.append((symbol, next_day_df['Open']))
                
        # C. EXECUTE ENTRIES
        for symbol, open_price in candidates:
            if len(active_positions) < MAX_POSITIONS and cash >= MAX_POSITION_ALLOCATION:
                entry_costs = MAX_POSITION_ALLOCATION * TRANSACTION_COST
                allocated_capital = MAX_POSITION_ALLOCATION - entry_costs
                shares_to_buy = allocated_capital / open_price
                
                cash -= MAX_POSITION_ALLOCATION
                active_positions[symbol] = {
                    'entry_price': open_price,
                    'shares': shares_to_buy,
                    'total_cost': MAX_POSITION_ALLOCATION,
                }
                
                trade_log.append({
                    'Symbol': symbol,
                    'Type': 'ENTRY',
                    'Signal_Date': current_date.strftime('%Y-%m-%d'),
                    'Execution_Date': next_date.strftime('%Y-%m-%d'),
                    'Price': open_price,
                    'PnL': 0.0,
                    'Return_Pct': 0.0,
                    'Reason': '52W High Breakout'
                })

# --- 4. BACKTEST RESULTS & SUMMARY ---
final_portfolio_value = cash
for symbol, pos in active_positions.items():
    last_date = all_stocks_data[symbol].index[-1]
    last_close = all_stocks_data[symbol].loc[last_date, 'Adj Close' if 'Adj Close' in all_stocks_data[symbol].columns else 'Close']
    final_portfolio_value += pos['shares'] * last_close

print("\n" + "="*40)
print("       LONG TERM STRATEGY METRICS      ")
print("="*40)
print(f"Initial Capital   : ${STARTING_CAPITAL:,.2f}")
print(f"Final Portfolio   : ${final_portfolio_value:,.2f}")
total_return = ((final_portfolio_value - STARTING_CAPITAL) / STARTING_CAPITAL) * 100
print(f"Total Net Return  : {total_return:.2f}%")
print(f"Remaining Cash    : ${cash:,.2f}")
print(f"Open Positions    : {len(active_positions)}")

df_trades = pd.DataFrame(trade_log)
exits = df_trades[df_trades['Type'] == 'EXIT'] if not df_trades.empty else pd.DataFrame()
equity_df = pd.DataFrame(equity_curve)
if not equity_df.empty:
    running_peak = equity_df['Equity'].cummax()
    max_drawdown = ((equity_df['Equity'] / running_peak) - 1).min() * 100
else:
    max_drawdown = 0.0

if not df_trades.empty:
    if len(exits) > 0:
        win_rate = (exits['PnL'] > 0).mean() * 100
        average_trade_return = exits['Return_Pct'].mean()
        print(f"Executed Trades   : {len(exits)}")
        print(f"Strategy Win Rate : {win_rate:.2f}%")
        print(f"Avg Trade Return  : {average_trade_return:.2f}%")
    else:
        win_rate = 0.0
        average_trade_return = 0.0
else:
    win_rate = 0.0
    average_trade_return = 0.0
    print("No historical trades were executed by the strategy rules.")
print(f"Max Drawdown      : {max_drawdown:.2f}%")
print("="*40)

# Persist every experiment so comparisons are reproducible outside the terminal.
trades_path = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_trades.csv")
metrics_path = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_metrics.csv")
df_trades.to_csv(trades_path, index=False)
pd.DataFrame([{
    'Experiment': EXPERIMENT_NAME,
    'Final Portfolio': final_portfolio_value,
    'Total Net Return %': total_return,
    'Max Drawdown %': max_drawdown,
    'Win Rate %': win_rate,
    'Number of Trades': len(exits),
    'Average Trade Return %': average_trade_return,
    'Open Positions': len(active_positions),
}]).to_csv(metrics_path, index=False)
print(f"Saved trades: {trades_path}")
print(f"Saved metrics: {metrics_path}")
