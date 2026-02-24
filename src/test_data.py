import yfinance as yf
import pandas as pd

def fetch_data(ticker_symbol, period="1y", interval="1d"):
    """
    Fetches historical data and news for a given ticker.
    """
    print(f"Fetching data for {ticker_symbol}...")
    ticker = yf.Ticker(ticker_symbol)
    
    # History
    hist = ticker.history(period=period, interval=interval)
    print(f"  - Downloaded {len(hist)} rows of price data.")
    
    # News
    news = ticker.news
    print(f"  - Found {len(news)} news items.")
    
    return hist, news

if __name__ == "__main__":
    # Test with a low volatility stock
    # KO = Coca-Cola, JNJ = Johnson & Johnson
    symbol = "KO" 
    hist, news = fetch_data(symbol)
    
    print("\n--- Price Data (Head) ---")
    print(hist.head())
    
    print("\n--- Latest News ---")
    if news:
        for i, item in enumerate(news[:3]):
            print(f"{i+1}. {item.get('title')} ({item.get('publisher')})")
    else:
        print("No news found via yfinance API.")
