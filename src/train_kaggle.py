import pandas as pd
from src.sentiment_model import SentimentModel
from sklearn.metrics import classification_report

def train_on_kaggle_dataset(dataset_path="data/financial sentiment.csv",
                            model_path="data/rf_model_kaggle.pkl", vectorizer_path="data/tfidf_kaggle.pkl"):
    """
    Trains the SentimentModel using a labeled Kaggle dataset.
    Expected columns: 'sentence' (text), 'sentiment' (label: negative, neutral, positive)
    """
    print(f"--- Training on External Dataset: {dataset_path} ---")
    
    try:
        # Load Data
        # Kaggle datasets vary. Let's assume a common format (Financial PhraseBank style)
        # Try reading with utf-8, fallback to latin-1
        try:
            df = pd.read_csv(dataset_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(dataset_path, encoding='latin-1')
            
        print(f"Loaded {len(df)} rows.")
        
        # Rename columns if needed to match our logic
        # Standardize labels to 1-5 scale
        # negative -> 1
        # neutral -> 3
        # positive -> 5
        
        # Simple auto-detection of column names (case-insensitive)
        df.columns = [str(c).strip().lower() for c in df.columns]
        text_col = 'sentence' if 'sentence' in df.columns else df.columns[0] # Fallback to first col
        label_col = 'sentiment' if 'sentiment' in df.columns else df.columns[1] # Fallback to second col
        
        print(f"Using Text Column: '{text_col}', Label Column: '{label_col}'")
        
        # Map labels
        label_map = {
            'negative': 1, 'neutral': 3, 'positive': 5,
            0: 1, 1: 3, 2: 5 # Some datasets use 0,1,2
        }
        
        # Apply mapping
        # If labels are already strings 'positive', etc.
        if not pd.api.types.is_numeric_dtype(df[label_col]):
            df['sentiment_score'] = df[label_col].str.lower().map(label_map)
        else:
             df['sentiment_score'] = df[label_col].map(label_map)
             
        # Drop unmapped rows (e.g. if partial matching failed)
        df = df.dropna(subset=['sentiment_score'])
        
        # The dataset repeats sentences with contradictory labels: they add noise and
        # leak between train and test, so every copy is dropped.
        df = df.drop_duplicates(subset=[text_col], keep=False).copy()
        
        # Prepare for SentimentModel
        df['clean_title'] = df[text_col].astype(str)
        
        print(f"Training on {len(df)} mapped samples...")
        
        # Train
        sm = SentimentModel()
        sm.train(df) # Uses 'clean_title' and 'sentiment_score'
        
        # Save
        sm.save_model(model_path, vectorizer_path)
        print("Model retrained and saved as 'rf_model_kaggle.pkl'")
        
    except FileNotFoundError:
        print(f"Error: {dataset_path} not found. Please download a dataset (e.g. Financial PhraseBank) and save it there.")
    except Exception as e:
        print(f"Error during training: {e}")

if __name__ == "__main__":
    train_on_kaggle_dataset()
