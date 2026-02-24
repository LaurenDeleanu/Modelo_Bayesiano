import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.preprocess import DataPreprocessor
from src.sentiment_model import SentimentModel
from src.bayesian_engine import BayesianEngine
import yfinance as yf
from datetime import timedelta

def run_backtest(ticker="KO", start_date="2024-01-01", end_date="2024-03-01"):
    print(f"--- Starting Backtest for {ticker} ---")
    
    # 1. Load Data
    # 1.A Prices
    print("Fetching Price Data...") # Using yfinance directly for simplicity in main loop
    price_df = yf.download(ticker, start=start_date, end=end_date)
    # Ensure index is datetime and valid
    if isinstance(price_df.columns, pd.MultiIndex):
        # Flatten if yfinance returns multi-index (common in new versions)
        price_df.columns = price_df.columns.get_level_values(0)
    
    # Calculate simple prior (e.g. previous close)
    price_df['PrevClose'] = price_df['Close'].shift(1)
    price_df.dropna(inplace=True)
    
    # 1.B News (Silver Dataset)
    print("Loading News Data...")
    try:
        news_df = pd.read_csv("data/labeled_news_silver.csv")
        news_df['datetime'] = pd.to_datetime(news_df['datetime']) # Ensure datetime
    except FileNotFoundError:
        print("Warning: labeled_news_silver.csv not found. Using neutral sentiment.")
        news_df = pd.DataFrame(columns=['datetime', 'clean_title', 'sentiment_score'])

    # 2. Initialize Models
    print("Initializing Models...")
    # Bayesian Engine
    initial_price = price_df.iloc[0]['PrevClose']
    engine = BayesianEngine(initial_price=initial_price)
    
    # Sentiment Model
    sm = SentimentModel()
    if not sm.load_model():
        print("Warning: Could not load Sentiment Model. Using default neutral predictions.")
    
    # 3. Backtest Loop
    results = []
    
    print(f"Running simulation from {price_df.index.min()} to {price_df.index.max()}...")
    
    for date, row in price_df.iterrows():
        # A. Get Context (Past Prices, News)
        # Find news for this day (or previous day if market open logic requires)
        # We'll use news from the same day before close (intraday) or prev day
        # For simplicity: News from strictly < Date
        today_news = news_df[
            (news_df['datetime'] >= date - timedelta(days=1)) & 
            (news_df['datetime'] < date + timedelta(days=1))
        ]
        
        # B. Determine Sentiment Score
        sentiment_score = 3 # Neutral default
        if not today_news.empty and hasattr(sm, 'model'):
            # Predict using our RF model on all headlines
            titles = today_news['clean_title'].tolist()
            if titles:
                scores = sm.predict_sentiment(titles)
                # Weighted average or Max impact?
                # User suggested Mean Weighted. Let's take Mean.
                sentiment_score = np.mean(scores)
        
        # C. Predict Next Price (Bayesian Prior + Sentiment Bias)
        pred_mu, pred_sigma = engine.predict_next(sentiment_score)
        
        # D. Observe Actual Price
        actual_price = row['Close']
        
        # E. Update Belief (Bayesian Posterior)
        post_mu, post_sigma = engine.update(actual_price)
        
        # Store
        results.append({
            'Date': date,
            'Actual': actual_price,
            'Predicted': pred_mu, # The prediction made BEFORE seeing the price
            'Posterior': post_mu, # The belief AFTER seeing the price
            'Sentiment': sentiment_score,
            'Sigma': np.sqrt(pred_sigma)
        })
        
    # 4. Analysis
    res_df = pd.DataFrame(results).set_index('Date')
    
    # RMSE
    rmse = np.sqrt(np.mean((res_df['Predicted'] - res_df['Actual'])**2))
    print(f"Backtest Complete. RMSE: {rmse:.4f}")
    
    # Save Results
    res_df.to_csv("data/backtest_results.csv")
    print("Results saved to data/backtest_results.csv")
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(res_df.index, res_df['Actual'], label='Actual Price', color='black', alpha=0.6)
    plt.plot(res_df.index, res_df['Predicted'], label='Bayesian Prediction (w/ Sentiment)', color='blue', linestyle='--')
    
    # Highlight Sentiment
    # Plot points where sentiment was strong (>3.5 or <2.5)
    strong_bullish = res_df[res_df['Sentiment'] > 3.5]
    strong_bearish = res_df[res_df['Sentiment'] < 2.5]
    
    plt.scatter(strong_bullish.index, strong_bullish['Predicted'], color='green', marker='^', zorder=5, label='Bullish Sentiment')
    plt.scatter(strong_bearish.index, strong_bearish['Predicted'], color='red', marker='v', zorder=5, label='Bearish Sentiment')
    
    plt.title(f"Bayesian Stock Prediction - {ticker} (RMSE: {rmse:.2f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("backtest_plot.png")
    print("Plot saved to backtest_plot.png")

if __name__ == "__main__":
    # Run for a short recent period where we might have Google News data
    # Note: GoogleNews might fetch recent news, so let's match the date range 
    # based on what we fetched in fetch_news.py (last 30 days)
    end = pd.Timestamp.now()
    start = end - timedelta(days=30)
    
    run_backtest(ticker="KO", start_date=start, end_date=end)
