import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def analyze_correlation(results_path="data/backtest_results.csv"):
    print("--- Running Correlation Analysis ---")
    
    # Load Backtest Results (which contains Price, Predicted, Sentiment)
    try:
        df = pd.read_csv(results_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
    except FileNotFoundError:
        print(f"Error: {results_path} not found.")
        return

    # Helper: Calculate Log Returns
    df['Return'] = np.log(df['Actual'] / df['Actual'].shift(1))
    
    # Features to Analyze
    # 1. Sentiment Score (Observed at T, used to predict T+1? Or observed at T-1?)
    # In main.py: "today_news" was used to predict "today_price". 
    # If news happens during the day and affects CLOSE, it's contemporaneous.
    # If news happens previous day, it's Lag 1.
    # Let's align them explicitly.
    
    # Target: Next Day Return
    df['Future_Return'] = df['Return'].shift(-1)
    
    # Feature 1: Sentiment (Raw)
    # Feature 2: Sentiment Change (Delta)
    df['Sentiment_Change'] = df['Sentiment'].diff()
    
    # Feature 3: Volatility (Rolling Std Dev of Returns)
    df['Volatility_5d'] = df['Return'].rolling(window=5).std()
    
    # Feature 4: Momentum (Return Lag 1, 3)
    df['Return_Lag1'] = df['Return'].shift(1)
    df['Return_Lag3'] = df['Return'].shift(3)
    
    # Drop NaNs created by shifts
    clean_df = df.dropna()
    
    # Select columns for Matrix
    cols = ['Future_Return', 'Sentiment', 'Sentiment_Change', 'Return_Lag1', 'Volatility_5d', 'Predicted']
    corr_matrix = clean_df[cols].corr()
    
    print("\nCorrelation Matrix (Target: Future_Return):")
    print(corr_matrix['Future_Return'].sort_values(ascending=False))
    
    # Plot Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Matrix: Features vs Future Returns")
    plt.tight_layout()
    output_plot = "analysis/correlation_matrix.png"
    plt.savefig(output_plot)
    print(f"\nHeatmap saved to {output_plot}")
    
    # Scatter Plot: Sentiment vs Future Return
    plt.figure(figsize=(8, 6))
    sns.regplot(x='Sentiment', y='Future_Return', data=clean_df, scatter_kws={'alpha':0.5})
    plt.title("Sentiment Score vs Next Day Log Return")
    plt.xlabel("Sentiment Score (1-5)")
    plt.ylabel("Next Day Log Return")
    plt.grid(True, alpha=0.3)
    plt.savefig("analysis/sentiment_vs_return.png")
    print("Scatter plot saved to analysis/sentiment_vs_return.png")

if __name__ == "__main__":
    analyze_correlation()
