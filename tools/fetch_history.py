"""One-off audit download: unadjusted prices, dividends and splits, including stocks that left the Nifty."""
import json, sys, time
from pathlib import Path
import yfinance as yf
OUT = Path("history"); OUT.mkdir(exist_ok=True)
today = [l.strip() for l in open("nifty50.txt") if l.strip() and not l.startswith("#")]
left = """WIPRO HEROMOTOCO INDUSINDBK BPCL BRITANNIA DIVISLAB LTIM LTM UPL HDFC SHREECEM IOC GAIL INDUSTOWER ZEEL VEDL
YESBANK SAMMAANCAP IBULHSGFIN HINDPETRO LUPIN AMBUJACEM AUROPHARMA BOSCHLTD ACC BANKBARODA TATAPOWER BHEL IDEA CAIRN PNB
NMDC IDFC DLF JINDALSTEL UNITDSPR RANBAXY JPASSOCIAT RELINFRA SIEMENS SAIL STER RCOM RPOWER TATAMTRDVR TMCV TATAMOTORS
ITCHOTELS KWIL NIFTYBEES SETFNIF50 HDFCNIFTY ICICINIFTY""".split()
status = {}
for t in dict.fromkeys(["^NSEI"] + today + left):
    sym = t if t.startswith("^") else t + ".NS"
    for a in range(3):
        try:
            d = yf.Ticker(sym).history(start="2005-01-01", auto_adjust=False, actions=True, raise_errors=True)
            if d.empty: raise ValueError("empty")
            d.index = d.index.tz_localize(None).normalize(); d.index.name = "Date"
            d = d[["Open","High","Low","Close","Adj Close","Volume","Dividends","Stock Splits"]]
            d.to_csv(OUT / (t.replace("^","IDX_").replace("&","_AND_") + ".csv"), float_format="%.6g" if False else "%.4f")
            status[t] = [len(d), str(d.index[0].date()), str(d.index[-1].date())]; break
        except Exception as e:
            status[t] = "FAIL " + str(e)[:150]; time.sleep(3 * (a + 1))
    print(t, status[t], flush=True); time.sleep(0.4)
(OUT / "_status.json").write_text(json.dumps(status, indent=1))
