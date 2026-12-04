import os
import yfinance as yf

# 1. Target directory
output_dir = r"C:\Users\Rahul K\Desktop\220_EMA"

# Ensure directory exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 2. Comprehensive 101 ticker list for the Nasdaq 100
symbols = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "ALGN", "ALNY", "AMAT",
    "AMD", "AMGN", "AMZN", "ANSS", "APP", "ARM", "ASML", "AVGO", "AXON", "BIIB",
    "BKR", "BKNG", "CDNS", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO",
    "CSX", "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC", "FANG", "FAST",
    "FER", "FTNT", "GEHC", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "ILMN", "INTC",
    "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LITE", "LULU", "MAR", "MCHP",
    "MDLZ", "MELI", "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR", "MU", "NFLX",
    "NVDA", "NXPI", "ODFL", "ORLY", "ORCL", "PANW", "PAYX", "PCAR", "PDD", "PEP",
    "PLTR", "PYPL", "QCOM", "REGN", "RKLB", "ROP", "ROST", "SBUX", "SHOP", "SNPS",
    "TEAM", "TMUS", "TSLA", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "WMT", "ZS",
    "STX"
]

# 3. Download data starting 2014-01-01 (1 year buffer for technical indicators)
start_date = "2014-01-01"
print(f"Downloading historical data since {start_date} for all {len(symbols)} tickers...")

for symbol in symbols:
    symbol_clean = str(symbol).strip().replace('.', '-')
    try:
        # Fetch daily historical data up to the current date
        stock_data = yf.download(symbol_clean, start=start_date, interval="1d", progress=False)
        
        if not stock_data.empty:
            file_path = os.path.join(output_dir, f"{symbol_clean}_daily.csv")
            stock_data.to_csv(file_path)
            print(f"Saved: {symbol_clean}_daily.csv")
        else:
            print(f"No data for: {symbol_clean}")
    except Exception as e:
        print(f"Failed to download {symbol_clean}: {e}")

print("\nSuccess! Historical data download complete.")