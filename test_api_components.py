from src.live_data import LiveDataProvider
from src.sentiment_model import SentimentModel


def test_pipeline():
    ticker = "KO"
    print(f"Testing pipeline components for {ticker}...")
    
    try:
        
        provider = LiveDataProvider(ticker)
        df = provider.get_market_data(lookback_days=10)
        print(f"Market Data fetched: {len(df)} rows. Last Close: {df.iloc[-1]['Close']}")
        
        news = provider.get_latest_news()
        print(f"News fetched: {len(news)} items.")
        
        
        sm = SentimentModel()
        loaded = False
        if sm.load_model("data/rf_model_kaggle.pkl", "data/tfidf_kaggle.pkl"):
            print("Loaded Kaggle Model")
            loaded = True
        elif sm.load_model("data/rf_model.pkl", "data/tfidf.pkl"):
            print("Loaded Default Model")
            loaded = True
            
        print(f"Model loaded? {loaded}")
        
        print("Live Data Provider check passed.")
        
    except Exception as e:
        print(f"Test Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
