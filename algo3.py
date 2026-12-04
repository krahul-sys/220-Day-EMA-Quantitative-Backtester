"""Live screener for the six-rule EMA-220 breakout strategy with Discord alerts.

Batch downloads 10-year daily market data, checks portfolio exit triggers,
screens for qualifying entry setups, and dispatches results to Discord.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Optional

import pandas as pd
import requests
import yfinance as yf

# ================= =========================
# CONFIGURATION
# ==========================================
DISCORD_WEBHOOK_URL = os.getenv(
    "DISCORD_WEBHOOK_URL",
    "https://discord.com/api/webhooks/1530509219999125609/kfs9w5JDEElxJpsToMZVEDhe3xxpZZfI4ai4vZERPB2j2YRN3NxKn4qwFDnYmEwo7sOI",
)

# Active trades: "SYMBOL": (Entry_Price, "YYYY-MM-DD")
ACTIVE_PORTFOLIO: dict[str, tuple[float, str]] = {
    # "AAPL": (310.50, "2026-07-13"),
}

SYMBOLS = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "ALGN", "ALNY", "AMAT",
    "AMD", "AMGN", "AMZN", "APP", "ARM", "ASML", "AVGO", "AXON", "BIIB", "BKR",
    "BKNG", "CDNS", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO", "CSX",
    "CTAS", "CTSH", "DASH", "DDOG", "DXCM", "EA", "EXC", "FANG", "FAST", "FER",
    "FTNT", "GEHC", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "ILMN", "INTC", "INTU",
    "ISRG", "KDP", "KHC", "KLAC", "LIN", "LITE", "LULU", "MAR", "MCHP", "MDLZ",
    "MELI", "META", "MNST", "MPWR", "MRVL", "MSFT", "MSTR", "MU", "NFLX", "NVDA",
    "NXPI", "ODFL", "ORLY", "ORCL", "PANW", "PAYX", "PCAR", "PDD", "PEP", "PLTR",
    "PYPL", "QCOM", "REGN", "RKLB", "ROP", "ROST", "SBUX", "SHOP", "SNPS", "STX",
    "TEAM", "TMUS", "TSLA", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "WMT", "ZS",
]

CACHE_DIR = Path(__file__).with_name(".yfinance_cache")
CACHE_DIR.mkdir(exist_ok=True)
yf.set_tz_cache_location(str(CACHE_DIR))


def enable_utf8_console() -> None:
    """Ensure local output renders Unicode/emojis cleanly across operating systems."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


enable_utf8_console()


def send_discord_message(content: str) -> None:
    """Send text or markdown payload to Discord Webhook, splitting into multiple messages if needed."""
    if not DISCORD_WEBHOOK_URL or "YOUR_DISCORD" in DISCORD_WEBHOOK_URL:
        print("[INFO] Webhook unconfigured. Local Output:\n")
        print(content)
        return

    max_chunk = 1950
    if len(content) <= max_chunk:
        payload = {"content": content}
        try:
            response = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=10)
            if response.status_code != 204:
                print(f"[ERROR] Failed to send Discord alert: {response.status_code}")
        except Exception as error:
            print(f"[ERROR] Discord dispatch failed: {error}")
    else:
        chunks = []
        current_chunk = ""
        lines = content.split("\n")
        
        for line in lines:
            if len(current_chunk) + len(line) + 1 <= max_chunk:
                current_chunk += line + "\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.rstrip())
                current_chunk = line + "\n"
        
        if current_chunk:
            chunks.append(current_chunk.rstrip())
        
        for chunk in chunks:
            payload = {"content": chunk}
            try:
                response = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=10)
                if response.status_code != 204:
                    print(f"[ERROR] Failed to send Discord alert: {response.status_code}")
            except Exception as error:
                print(f"[ERROR] Discord dispatch failed: {error}")


def fetch_all_data(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Download 10-year historical daily data for all symbols in a single bulk request."""
    all_tickers = sorted(list(set(symbols + list(ACTIVE_PORTFOLIO.keys()))))
    print(f"Batch downloading 10-year data for {len(all_tickers)} symbols...")

    try:
        raw_data = yf.download(
            tickers=all_tickers,
            period="10y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as err:
        print(f"[CRITICAL] Batch download failed: {err}")
        return {}

    parsed_map: dict[str, pd.DataFrame] = {}
    is_multi = len(all_tickers) > 1

    for symbol in all_tickers:
        try:
            df = raw_data[symbol].copy() if is_multi else raw_data.copy()
            df = df.dropna(how="all")

            if df.empty or len(df) < 252:
                continue

            if not {"Open", "High", "Low", "Close"}.issubset(df.columns):
                continue

            close = df["Close"]
            low = df["Low"]

            df["SMA_50"] = close.rolling(50).mean()
            df["SMA_150"] = close.rolling(150).mean()
            df["EMA_220"] = close.ewm(span=220, adjust=False).mean()
            df["LOW_52W"] = low.shift(1).rolling(252).min()
            df["PREVIOUS_52W_HIGH"] = df["High"].shift(1).rolling(252).max()
            df["DIPPED_BELOW_EMA"] = low < df["EMA_220"]
            df["DIP_IN_LAST_90_DAYS"] = df["DIPPED_BELOW_EMA"].rolling(63, min_periods=1).max().astype(bool)

            parsed_map[symbol] = df
        except Exception as e:
            print(f"  {symbol}: Preparation error ({e})")

    print(f"Successfully processed {len(parsed_map)} symbols.")
    return parsed_map


def check_portfolio_exits(data_map: dict[str, pd.DataFrame]) -> list[str]:
    """Evaluate active portfolio positions against trailing stop and EMA-220 exit rules."""
    if not ACTIVE_PORTFOLIO:
        return []

    exit_alerts: list[str] = []
    print(f"Checking portfolio exits for {len(ACTIVE_PORTFOLIO)} active position(s)...")

    for symbol, (entry_price, entry_date_str) in ACTIVE_PORTFOLIO.items():
        if symbol not in data_map:
            continue

        data = data_map[symbol]
        latest_close = float(data["Close"].iloc[-1])
        latest_ema = float(data["EMA_220"].iloc[-1])
        drawdown_pct = ((latest_close - entry_price) / entry_price) * 100

        days_held_str = ""
        if entry_date_str:
            try:
                entry_dt = datetime.strptime(entry_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                days_held = (datetime.now(timezone.utc) - entry_dt).days
                days_held_str = f" | `{days_held} days held`"
            except ValueError:
                days_held_str = ""

        if drawdown_pct <= -15.0:
            exit_alerts.append(
                f"⚠️ **EXIT ALERT - {symbol}**: Hit 15% stop-loss!\n"
                f"   • Current Price: `${latest_close:.2f}` (Entry: `${entry_price:.2f}`, Return: `{drawdown_pct:.2f}%`){days_held_str}"
            )
        elif latest_close < latest_ema:
            exit_alerts.append(
                f"⚠️ **EXIT ALERT - {symbol}**: Closed below 220 EMA (`${latest_ema:.2f}`).\n"
                f"   • Current Price: `${latest_close:.2f}`{days_held_str}"
            )

    return exit_alerts


def evaluate_symbol(symbol: str, data: pd.DataFrame) -> Optional[dict]:
    """Return the current signal details, or None when the symbol does not qualify."""
    row = data.iloc[-1]
    needed = ["SMA_50", "SMA_150", "EMA_220", "LOW_52W", "PREVIOUS_52W_HIGH"]
    if row[needed].isna().any():
        return None

    close_price = float(row["Close"])
    checks = [
        row["SMA_150"] > row["EMA_220"],
        close_price > row["SMA_50"],
        row["SMA_50"] > row["SMA_150"],
        close_price > 1.25 * row["LOW_52W"],
        bool(row["DIP_IN_LAST_90_DAYS"]),
        close_price > row["PREVIOUS_52W_HIGH"],
    ]
    if not all(checks):
        return None

    return {
        "Symbol": symbol,
        "Signal date": data.index[-1].date().isoformat(),
        "Close": close_price,
        "SMA 50": float(row["SMA_50"]),
        "SMA 150": float(row["SMA_150"]),
        "EMA 220": float(row["EMA_220"]),
        "52W high exceeded": float(row["PREVIOUS_52W_HIGH"]),
    }


def profile_historical_performance(data: pd.DataFrame) -> dict:
    """Backtest distinct six-rule signals over up to ten years of daily data."""
    empty_profile = {
        "Hist Win %": float("nan"),
        "Hist Avg Return": float("nan"),
        "Past Sample Size": 0,
    }

    if len(data) < 273:
        return empty_profile

    close = data["Close"]
    valid_signal = (
        (data["SMA_150"] > data["EMA_220"])
        & (close > data["SMA_50"])
        & (data["SMA_50"] > data["SMA_150"])
        & (close > 1.25 * data["LOW_52W"])
        & data["DIP_IN_LAST_90_DAYS"]
        & (close > data["PREVIOUS_52W_HIGH"])
    ).fillna(False)

    unique_signal = valid_signal & ~valid_signal.shift(1, fill_value=False)
    returns: list[float] = []

    for signal_date in data.index[unique_signal]:
        signal_idx = data.index.get_loc(signal_date)
        entry_idx = signal_idx + 1
        exit_idx = entry_idx + 20
        if exit_idx >= len(data):
            continue

        entry_open = data["Open"].iloc[entry_idx]
        if pd.isna(entry_open) or entry_open <= 0:
            continue

        stop_price = entry_open * 0.85
        exit_price: Optional[float] = None

        for day_idx in range(entry_idx, min(exit_idx + 1, len(data))):
            day_open = data["Open"].iloc[day_idx]
            day_low = data["Low"].iloc[day_idx]
            day_close = data["Close"].iloc[day_idx]
            day_ema = data["EMA_220"].iloc[day_idx]

            if not pd.isna(day_open) and day_open < stop_price:
                exit_price = day_open
                break
            elif not pd.isna(day_low) and day_low <= stop_price:
                exit_price = stop_price
                break
            elif not pd.isna(day_close) and not pd.isna(day_ema) and day_close < day_ema:
                exit_price = day_close
                break

        if exit_price is None:
            exit_price = data["Close"].iloc[exit_idx]

        if pd.isna(exit_price):
            continue

        returns.append(((exit_price - entry_open) / entry_open) * 100)

    if not returns:
        return empty_profile

    ret_series = pd.Series(returns)
    return {
        "Hist Win %": float((ret_series > 0).mean() * 100),
        "Hist Avg Return": float(ret_series.mean()),
        "Past Sample Size": len(ret_series),
    }


def main() -> None:
    data_map = fetch_all_data(SYMBOLS)
    if not data_map:
        send_discord_message("❌ **ERROR**: Failed to retrieve market data.")
        return

    exit_triggers = check_portfolio_exits(data_map)
    if exit_triggers:
        exit_msg = "🚨 **PORTFOLIO EXIT ALERTS DETECTED** 🚨\n" + "\n".join(exit_triggers)
        send_discord_message(exit_msg)

    print(f"Screening {len(SYMBOLS)} universe symbols...")
    signals: list[dict] = []

    for symbol in SYMBOLS:
        if symbol not in data_map:
            continue

        result = evaluate_symbol(symbol, data_map[symbol])
        if result is not None:
            result.update(profile_historical_performance(data_map[symbol]))
            signals.append(result)

    if not signals:
        send_discord_message("🔍 **SCAN COMPLETE**: No stocks meet all six entry requirements today.")
        return

    output = pd.DataFrame(signals).sort_values("Symbol")
    table_str = output.to_string(index=False, formatters={
        "Close": "${:,.2f}".format,
        "SMA 50": "${:,.2f}".format,
        "SMA 150": "${:,.2f}".format,
        "EMA 220": "${:,.2f}".format,
        "52W high exceeded": "${:,.2f}".format,
        "Hist Win %": lambda val: "N/A" if pd.isna(val) else f"{val:.2f}%",
        "Hist Avg Return": lambda val: "N/A" if pd.isna(val) else f"{val:.2f}%",
    })

    table_output = (
        f"🟢 **QUALIFYING STOCKS FOUND ({len(output)})**\n"
        f"```text\n{table_str}\n```"
    )
    send_discord_message(table_output)

    eligible = output[output["Past Sample Size"] >= 3].copy()
    if eligible.empty:
        pick_output = "=== STRATEGY PICK ===\nNo pick generated: None of today's qualifiers have at least 3 historical setups."
    else:
        eligible["Strategy Score"] = eligible["Hist Win %"] + eligible["Hist Avg Return"]
        pick = eligible.sort_values(
            ["Strategy Score", "Hist Win %", "Hist Avg Return", "Past Sample Size"],
            ascending=False,
        ).iloc[0]

        pick_output = (
            f"=== **STRATEGY PICK & REASONING** ===\n"
            f"🎯 Strategy suggests **{pick['Symbol']}** for tomorrow's entry.\n"
            f"• Strongest combined score: `{pick['Strategy Score']:.2f}`\n"
            f"• Historical Win Rate: `{pick['Hist Win %']:.2f}%`\n"
            f"• Past Sample Size: `{int(pick['Past Sample Size'])}` setups\n"
            f"• Historical Avg 20-day Return: `{pick['Hist Avg Return']:.2f}%`"
        )

    send_discord_message(pick_output)


if __name__ == "__main__":
    main()
