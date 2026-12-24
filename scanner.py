import logging
import warnings
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

def _extract_series(df: pd.DataFrame, field: str, ticker: str) -> pd.Series:
    if isinstance(df.columns, pd.MultiIndex):
        if (field, ticker) in df.columns:
            s = df[(field, ticker)]
        else:
            s = df[field].iloc[:, 0]
    else:
        s = df[field]
    return pd.to_numeric(s, errors="coerce").dropna()

def advanced_stock_scanner(ticker_list: list[str], batch_size: int = 50):
    results = []
    skipped = []
    print(f"Total {len(ticker_list)} stocks scanning started...\n")

    for i in range(0, len(ticker_list), batch_size):
        batch = ticker_list[i : i + batch_size]
        try:
            batch_data = yf.download(
                tickers=batch,
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"Batch {i // batch_size + 1} error: {e}")
            continue

        if batch_data is None or batch_data.empty:
            continue

        for ticker in batch:
            try:
                if isinstance(batch_data.columns, pd.MultiIndex):
                    if ticker not in batch_data.columns.get_level_values(0):
                        skipped.append((ticker, "No data"))
                        continue
                    stock_df = batch_data[ticker].dropna(how="all")
                else:
                    stock_df = batch_data.dropna(how="all")

                close_prices = _extract_series(stock_df, "Close", ticker)
                high_prices = _extract_series(stock_df, "High", ticker)

                close_prices = close_prices[~close_prices.index.duplicated(keep="last")].sort_index()
                high_prices = high_prices[~high_prices.index.duplicated(keep="last")].sort_index()

                if len(close_prices) < 200 or len(high_prices) < 200:
                    skipped.append((ticker, "Less than 200 bars"))
                    continue

                dma_30 = close_prices.rolling(window=30).mean().iloc[-1]
                dma_50 = close_prices.rolling(window=50).mean().iloc[-1]
                dma_200 = close_prices.rolling(window=200).mean().iloc[-1]
                cmp = close_prices.iloc[-1]

                if pd.isna(dma_200) or dma_200 == 0:
                    skipped.append((ticker, "Invalid 200 DMA"))
                    continue

                dist_200_dma = ((cmp - dma_200) / dma_200) * 100
                high_date = high_prices.tail(252).idxmax()
                car_data = close_prices.loc[high_date:]

                if len(car_data) < 10:
                    skipped.append((ticker, "CAR window < 10 days"))
                    continue

                last_10_car = car_data.expanding().mean().tail(10)
                car_positive = bool((last_10_car.diff().dropna() >= -1e-9).all())

                if (cmp > dma_30) and (cmp > dma_50) and (cmp > dma_200) and car_positive:
                    candle_date = pd.Timestamp(close_prices.index[-1]).strftime("%d-%m-%Y")
                    results.append({
                        "Date": candle_date,
                        "Stock": ticker.replace(".NS", ""),
                        "CMP": round(float(cmp), 2),
                        "30 DMA": round(float(dma_30), 2),
                        "50 DMA": round(float(dma_50), 2),
                        "200 DMA": round(float(dma_200), 2),
                        "200 DMA Dist %": round(float(dist_200_dma), 2),
                        "CAR Status": "Positive",
                        "Action": "Positive Breakout",
                    })
            except Exception as e:
                skipped.append((ticker, str(e)))

    print(f"Scan complete: {len(results)} breakouts found, {len(skipped)} skipped.")
    df_positive = pd.DataFrame(results)
    if not df_positive.empty:
        df_positive = df_positive.sort_values(by="200 DMA Dist %", ascending=True).reset_index(drop=True)
    return df_positive, skipped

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
    "WAAREEENER.NS", "WIPRO.NS", "YESBANK.NS", "ZYDUSLIFE.NS",
]

if __name__ == "__main__":
    df_pos, skipped_stocks = advanced_stock_scanner(my_stocks)
    print("\n--- FINAL POSITIVE BREAKOUT STOCKS ---")
    if df_pos.empty:
        print("No breakout stocks found today.")
    else:
        print(df_pos.to_string(index=False))
        df_pos.to_excel("Final_Breakout_List.xlsx", index=False)
        print("\nSaved: Final_Breakout_List.xlsx")
