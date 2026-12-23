import logging
import warnings

import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_PCT = 0.0628       # 6.28%
STOP_LOSS_PCT = 0.0314    # 3.14%
COST_PCT = 0.003          # 0.30% total estimated costs

PERIOD = "5y"
INTERVAL = "1d"
BATCH_SIZE = 40

# True: current day's incomplete candle is excluded.
EXCLUDE_TODAY = True

OUTPUT_FILE = "Final_CAR_Backtest.xlsx"


# ============================================================
# STOCK DATA EXTRACTION
# ============================================================

def extract_ticker_data(data, ticker):
    """Extract one ticker's OHLC data from yfinance output."""

    if data is None or data.empty:
        return None

    if not isinstance(data.columns, pd.MultiIndex):
        return data.copy()

    for level in range(data.columns.nlevels):
        values = data.columns.get_level_values(level)

        if ticker in values:
            try:
                result = data.xs(
                    ticker,
                    axis=1,
                    level=level,
                    drop_level=True
                )

                if isinstance(result.columns, pd.MultiIndex):
                    result.columns = result.columns.get_level_values(-1)

                return result.copy()

            except (KeyError, ValueError):
                pass

    return None


def download_stock_data(ticker_list, period, batch_size):
    """Download in batches and retry failed tickers individually."""

    stock_data = {}
    download_errors = []

    for start in range(0, len(ticker_list), batch_size):
        batch = ticker_list[start:start + batch_size]

        print(
            f"Downloading batch "
            f"{start // batch_size + 1} "
            f"({len(batch)} stocks)..."
        )

        try:
            batch_data = yf.download(
                tickers=batch,
                period=period,
                interval=INTERVAL,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False
            )
        except Exception as e:
            batch_data = pd.DataFrame()
            download_errors.append({
                "Stock": ",".join(batch),
                "Reason": f"Batch download failed: {str(e)}"
            })

        for ticker in batch:
            df = extract_ticker_data(batch_data, ticker)

            if df is not None and not df.empty:
                stock_data[ticker] = df
                continue

            # Retry individually if batch data is missing.
            try:
                single_data = yf.download(
                    tickers=ticker,
                    period=period,
                    interval=INTERVAL,
                    auto_adjust=True,
                    progress=False,
                    threads=False
                )

                # MultiIndex से सुरक्षित निकालने के लिए extract_ticker_data का उपयोग
                single_df = extract_ticker_data(single_data, ticker)

                if single_df is not None and not single_df.empty:
                    stock_data[ticker] = single_df
                else:
                    download_errors.append({
                        "Stock": ticker,
                        "Reason": "No data returned"
                    })

            except Exception as e:
                download_errors.append({
                    "Stock": ticker,
                    "Reason": f"Individual download failed: {str(e)}"
                })

    return stock_data, download_errors


# ============================================================
# DATA CLEANING
# ============================================================

def clean_stock_data(df):

    required = ["Open", "High", "Low", "Close"]

    if df is None or df.empty:
        return None

    df = df.copy()

    # Normalize column names.
    df.columns = [str(c).strip().title() for c in df.columns]

    if not all(col in df.columns for col in required):
        return None

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    if EXCLUDE_TODAY and not df.empty:
        last_date = pd.Timestamp(df.index[-1])

        if last_date.tzinfo is not None:
            last_date = last_date.tz_convert("Asia/Kolkata")

        today = pd.Timestamp.now(tz="Asia/Kolkata").date()

        if last_date.date() >= today:
            df = df.iloc[:-1]

    return df if not df.empty else None


# ============================================================
# CAR STRATEGY BACKTEST
# ============================================================

def backtest_car_strategy(
    ticker_list,
    period=PERIOD,
    target_pct=TARGET_PCT,
    stop_loss_pct=STOP_LOSS_PCT,
    cost_pct=COST_PCT
):

    trades = []
    open_positions = []
    skipped = []

    ticker_list = list(dict.fromkeys(ticker_list))

    print("\n==========================================")
    print("       CAR STRATEGY BACKTEST")
    print("==========================================")
    print(f"Total Stocks : {len(ticker_list)}")
    print(f"Period       : {period}")
    print(f"Target       : {target_pct * 100:.2f}%")
    print(f"Stop Loss    : {stop_loss_pct * 100:.2f}%")
    print(f"Cost         : {cost_pct * 100:.2f}%")
    print("==========================================\n")

    stock_data, download_errors = download_stock_data(
        ticker_list,
        period,
        BATCH_SIZE
    )

    skipped.extend(download_errors)

    for ticker in ticker_list:

        try:
            raw_df = stock_data.get(ticker)
            df = clean_stock_data(raw_df)

            if df is None or len(df) < 260:
                skipped.append({
                    "Stock": ticker,
                    "Reason": "Insufficient historical data"
                })
                continue

            open_p = df["Open"]
            high_p = df["High"]
            low_p = df["Low"]
            close_p = df["Close"]

            # Moving averages
            dma_30 = close_p.rolling(30).mean()
            dma_50 = close_p.rolling(50).mean()
            dma_200 = close_p.rolling(200).mean()

            in_trade = False
            entry_price = None
            entry_date = None
            target_price = None
            sl_price = None

            # आखिरी कैंडल तक लूप ताकि आखिरी दिन का Exit भी चेक हो सके
            for i in range(251, len(df)):

                curr_date = df.index[i]

                # ------------------------------------------------
                # EXIT CHECK
                # ------------------------------------------------

                if in_trade:

                    day_open = float(open_p.iloc[i])
                    day_high = float(high_p.iloc[i])
                    day_low = float(low_p.iloc[i])

                    exit_price = None
                    exit_reason = None

                    # Gap-down / Gap-up
                    if day_open <= sl_price:
                        exit_price = day_open
                        exit_reason = "SL Hit (Gap Down)"

                    elif day_open >= target_price:
                        exit_price = day_open
                        exit_reason = "Target Hit (Gap Up)"

                    # Intraday check:
                    # If both hit on same day, assume SL first.
                    elif day_low <= sl_price:
                        exit_price = sl_price
                        exit_reason = "Stop-Loss Hit"

                    elif day_high >= target_price:
                        exit_price = target_price
                        exit_reason = "Target Hit"

                    if exit_price is not None:

                        gross_return = (
                            (exit_price - entry_price) / entry_price
                        )
                        net_return = gross_return - cost_pct

                        trades.append({
                            "Stock": ticker.replace(".NS", ""),
                            "Entry Date": pd.Timestamp(entry_date).strftime("%Y-%m-%d"),
                            "Entry Price": round(entry_price, 2),
                            "Exit Date": pd.Timestamp(curr_date).strftime("%Y-%m-%d"),
                            "Exit Price": round(exit_price, 2),
                            "Gross Return %": round(gross_return * 100, 2),
                            "Net Return %": round(net_return * 100, 2),
                            "Exit Reason": exit_reason
                        })

                        in_trade = False

                    # Do not enter again on the same candle.
                    continue

                # ------------------------------------------------
                # ENTRY CHECK (आखिरी दिन नई Entry नहीं, क्योंकि अगला दिन मौजूद नहीं)
                # ------------------------------------------------

                if i >= len(df) - 1:
                    continue

                cmp = float(close_p.iloc[i])
                ma30 = dma_30.iloc[i]
                ma50 = dma_50.iloc[i]
                ma200 = dma_200.iloc[i]

                if pd.isna(ma30) or pd.isna(ma50) or pd.isna(ma200):
                    continue

                dma_condition = (
                    cmp > ma30 and
                    cmp > ma50 and
                    cmp > ma200
                )

                if not dma_condition:
                    continue

                # 52-week high using current and previous 251 bars
                window_high = high_p.iloc[i - 251:i + 1]
                high_date = window_high.idxmax()
                high_position = df.index.get_loc(high_date)

                car_data = close_p.iloc[high_position:i + 1]

                if len(car_data) < 10:
                    continue

                last_10_car = car_data.expanding().mean().tail(10)

                car_condition = (
                    last_10_car.diff().dropna() >= -1e-9
                ).all()

                if not car_condition:
                    continue

                # Next trading day's Open for entry.
                next_open = open_p.iloc[i + 1]

                if pd.isna(next_open) or float(next_open) <= 0:
                    continue

                entry_price = float(next_open)
                entry_date = df.index[i + 1]
                target_price = entry_price * (1 + target_pct)
                sl_price = entry_price * (1 - stop_loss_pct)
                in_trade = True

            # ----------------------------------------------------
            # OPEN POSITION CHECK AT END OF DATA
            # ----------------------------------------------------

            if in_trade:

                last_close = float(close_p.iloc[-1])
                unrealized_gross = (
                    (last_close - entry_price) / entry_price
                )
                unrealized_net = unrealized_gross - cost_pct

                open_positions.append({
                    "Stock": ticker.replace(".NS", ""),
                    "Entry Date": pd.Timestamp(entry_date).strftime("%Y-%m-%d"),
                    "Entry Price": round(entry_price, 2),
                    "Last Date": pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d"),
                    "Last Close": round(last_close, 2),
                    "Target Price": round(target_price, 2),
                    "Stop Loss": round(sl_price, 2),
                    "Unrealized Net Return %": round(unrealized_net * 100, 2),
                    "Status": "OPEN - Not an actual exit"
                })

        except Exception as e:
            skipped.append({
                "Stock": ticker,
                "Reason": f"Processing error: {str(e)}"
            })

    return (
        pd.DataFrame(trades),
        pd.DataFrame(open_positions),
        pd.DataFrame(skipped)
    )


# ============================================================
# BACKTEST REPORT
# ============================================================

def create_backtest_summary(trades, open_positions):

    if trades.empty:
        return pd.DataFrame([{
            "Total Closed Trades": 0,
            "Wins": 0,
            "Losses": 0,
            "Win Rate %": 0,
            "Average Net Return %": 0,
            "Total Net Return % (Sum)": 0,
            "Profit Factor": 0,
            "Maximum Drawdown % (Trade Sequence Proxy)": 0,
            "Open Positions": len(open_positions)
        }]), pd.DataFrame()

    returns = trades["Net Return %"] / 100
    wins = returns[returns > 0]
    losses = returns[returns < 0]

    total_trades = len(trades)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = (win_count / total_trades) * 100

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0

    ordered = trades.copy()
    ordered["_exit"] = pd.to_datetime(ordered["Exit Date"])
    ordered = ordered.sort_values("_exit").reset_index(drop=True)

    equity = 100.0
    peak = 100.0
    max_drawdown = 0.0
    equity_rows = []

    for index, row in ordered.iterrows():
        equity *= (1 + row["Net Return %"] / 100)
        peak = max(peak, equity)
        drawdown = ((equity - peak) / peak) * 100
        max_drawdown = min(max_drawdown, drawdown)

        equity_rows.append({
            "Trade No": index + 1,
            "Stock": row["Stock"],
            "Exit Date": row["Exit Date"],
            "Net Return %": row["Net Return %"],
            "Trade Sequence Equity": round(equity, 2),
            "Drawdown %": round(drawdown, 2)
        })

    summary = pd.DataFrame([{
        "Total Closed Trades": total_trades,
        "Wins": win_count,
        "Losses": loss_count,
        "Win Rate %": round(win_rate, 2),
        "Average Net Return %": round(returns.mean() * 100, 2),
        "Total Net Return % (Sum)": round(returns.sum() * 100, 2),
        "Profit Factor": round(profit_factor, 2),
        "Maximum Drawdown % (Trade Sequence Proxy)": round(max_drawdown, 2),
        "Open Positions": len(open_positions)
    }])

    return summary, pd.DataFrame(equity_rows)


# ============================================================
# YOUR 210 STOCK LIST (LTIM.NS Fixed)
# ============================================================

my_stocks = [
    "360ONE.NS", "ABB.NS", "APLAPOLLO.NS", "AUBANK.NS", "ADANIENSOL.NS",
    "ADANIENT.NS", "ADANIGREEN.NS", "ADANIPORTS.NS", "ADANIPOWER.NS", "ABCAPITAL.NS",
    "ALKEM.NS", "AMBER.NS", "AMBUJACEM.NS", "ANGELONE.NS", "APOLLOHOSP.NS",
    "ASHOKLEY.NS", "ASIANPAINT.NS", "ASTRAL.NS", "AUROPHARMA.NS", "DMART.NS",
    "AXISBANK.NS", "BSE.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BAJAJHLDNG.NS", "BANDHANBNK.NS", "BANKBARODA.NS", "BANKINDIA.NS", "BDL.NS",
    "BEL.NS", "BHARATFORG.NS", "BHEL.NS", "BPCL.NS", "BHARTIARTL.NS",
    "BIOCON.NS", "BLUESTARCO.NS", "BOSCHLTD.NS", "BRITANNIA.NS", "CGPOWER.NS",
    "CANBK.NS", "CDSL.NS", "CHOLAFIN.NS", "CIPLA.NS", "COALINDIA.NS",
    "COCHINSHIP.NS", "COFORGE.NS", "COLPAL.NS", "CAMS.NS", "CONCOR.NS",
    "CROMPTON.NS", "CUMMINSIND.NS", "DLF.NS", "DABUR.NS", "DALBHARAT.NS",
    "DELHIVERY.NS", "DIVISLAB.NS", "DIXON.NS", "DRREDDY.NS", "ETERNAL.NS",
    "EICHERMOT.NS", "EXIDEIND.NS", "FORCEMOT.NS", "NYKAA.NS", "FORTIS.NS",
    "GAIL.NS", "GVT&D.NS", "GMRAIRPORT.NS", "GLENMARK.NS", "GODFRYPHLP.NS",
    "GODREJCP.NS", "GODREJPROP.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCAMC.NS",
    "HDFCBANK.NS", "HDFCLIFE.NS", "HAVELLS.NS", "HEROMOTOCO.NS", "HINDALCO.NS",
    "HAL.NS", "HINDPETRO.NS", "HINDUNILVR.NS", "HINDZINC.NS", "POWERINDIA.NS",
    "HYUNDAI.NS", "ICICIBANK.NS", "ICICIGI.NS", "ICICIPRULI.NS", "IDFCFIRSTB.NS",
    "ITC.NS", "INDIANB.NS", "IEX.NS", "IOC.NS", "IRFC.NS", "IREDA.NS",
    "INDUSTOWER.NS", "INDUSINDBK.NS", "NAUKRI.NS", "INFY.NS", "INOXWIND.NS",
    "INDIGO.NS", "JINDALSTEL.NS", "JSWENERGY.NS", "JSWSTEEL.NS", "JIOFIN.NS",
    "JUBLFOOD.NS", "KEI.NS", "KPITTECH.NS", "KALYANKJIL.NS", "KAYNES.NS",
    "KFINTECH.NS", "KOTAKBANK.NS", "LTF.NS", "LICHSGFIN.NS", "LTIM.NS",
    "LT.NS", "LAURUSLABS.NS", "LICI.NS", "LODHA.NS", "LUPIN.NS",
    "M&M.NS", "MANAPPURAM.NS", "MANKIND.NS", "MARICO.NS", "MARUTI.NS",
    "MFSL.NS", "MAXHEALTH.NS", "MAZDOCK.NS", "MOTILALOFS.NS", "MPHASIS.NS",
    "MCX.NS", "MUTHOOTFIN.NS", "NBCC.NS", "NHPC.NS", "NMDC.NS",
    "NTPC.NS", "NATIONALUM.NS", "NESTLEIND.NS", "NAM-INDIA.NS", "NUVAMA.NS",
    "OBEROIRLTY.NS", "ONGC.NS", "OIL.NS", "PAYTM.NS", "OFSS.NS",
    "POLICYBZR.NS", "PGEL.NS", "PIIND.NS", "PNBHOUSING.NS", "PAGEIND.NS",
    "PATANJALI.NS", "PERSISTENT.NS", "PETRONET.NS", "PIDILITIND.NS", "POLYCAB.NS",
    "PFC.NS", "POWERGRID.NS", "PREMIERENE.NS", "PRESTIGE.NS", "PNB.NS",
    "RBLBANK.NS", "RECLTD.NS", "RADICO.NS", "RVNL.NS", "RELIANCE.NS",
    "SBICARD.NS", "SBILIFE.NS", "SHREECEM.NS", "SRF.NS", "MOTHERSON.NS",
    "SHRIRAMFIN.NS", "SIEMENS.NS", "SOLARINDS.NS", "SONACOMS.NS", "SBIN.NS",
    "SAIL.NS", "SUNPHARMA.NS", "SUPREMEIND.NS", "SUZLON.NS", "SWIGGY.NS",
    "TATACONSUM.NS", "TVSMOTOR.NS", "TCS.NS", "TATAELXSI.NS", "TMPV.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "TECHM.NS", "FEDERALBNK.NS", "INDHOTEL.NS",
    "PHOENIXLTD.NS", "TITAN.NS", "TORNTPHARM.NS", "TRENT.NS", "TIINDIA.NS",
    "UNOMINDA.NS", "UPL.NS", "ULTRACEMCO.NS", "UNIONBANK.NS", "UNITDSPR.NS",
    "VBL.NS", "VEDL.NS", "VMM.NS", "IDEA.NS", "VOLTAS.NS",
    "WAAREEENER.NS", "WIPRO.NS", "YESBANK.NS", "ZYDUSLIFE.NS"
]


# ============================================================
# RUN BACKTEST
# ============================================================

if __name__ == "__main__":

    bt_results, open_results, skipped_results = backtest_car_strategy(
        my_stocks
    )

    summary, equity_curve = create_backtest_summary(
        bt_results,
        open_results
    )

    print("\n==========================================")
    print("             BACKTEST SUMMARY")
    print("==========================================")
    print(summary.to_string(index=False))

    print("\n--- LAST 10 CLOSED TRADES ---")
    if not bt_results.empty:
        print(bt_results.tail(10).to_string(index=False))
    else:
        print("No closed trades found.")

    print("\n--- OPEN POSITIONS ---")
    if not open_results.empty:
        print(open_results.to_string(index=False))
    else:
        print("No open positions.")

    print("\n--- SKIPPED STOCKS / ERRORS ---")
    if not skipped_results.empty:
        print(skipped_results.to_string(index=False))
    else:
        print("No skipped stocks.")

    # Export all reports into one Excel file.
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        bt_results.to_excel(writer, sheet_name="Trade History", index=False)
        open_results.to_excel(writer, sheet_name="Open Positions", index=False)
        skipped_results.to_excel(writer, sheet_name="Skipped Stocks", index=False)
        equity_curve.to_excel(writer, sheet_name="Equity Curve", index=False)

    print(f"\nExcel report saved: {OUTPUT_FILE}")

    # Google Colab download (automatically skipped elsewhere).
    try:
        from google.colab import files
        files.download(OUTPUT_FILE)
    except ImportError:
        pass
