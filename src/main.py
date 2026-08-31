import os
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')
import gc
import sys

# Ensure NLTK data is downloaded
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

# -------------------- SMAPE Metric --------------------
def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error with guard for division by zero."""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denominator = np.where(denominator == 0, 1e-10, denominator)
    return 100 * np.mean(np.abs(y_pred - y_true) / denominator)

# -------------------- Feature Engineering Class --------------------
class EnhancedTextFeatureEngineer:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        try:
            self.lemmatizer = WordNetLemmatizer()
        except:
            self.lemmatizer = None
        
        self.premium_brands = ['apple', 'samsung', 'sony', 'dell', 'hp', 'lenovo', 'nike', 'adidas', 'gucci', 'canon', 'nikon', 'bose', 'microsoft', 'patagonia', 'louis vuitton', 'chanel', 'hermes']
        self.categories = {
            'electronics': ['phone', 'laptop', 'tablet', 'camera', 'headphone', 'speaker', 'charger', 'mouse', 'keyboard', 'monitor', 'smartwatch', 'tv', 'television', 'gaming', 'console'],
            'clothing': ['shirt', 'pant', 'dress', 'shoe', 'jacket', 'jeans', 'sneaker', 'tshirt', 'shorts', 'sweater', 'hoodie', 'apparel', 'fashion', 'footwear'],
            'home': ['furniture', 'chair', 'table', 'bed', 'sofa', 'lamp', 'mattress', 'desk', 'decor'],
            'appliances': ['refrigerator', 'microwave', 'oven', 'washing', 'vacuum', 'blender', 'toaster'],
            'groceries': ['food', 'drink', 'snack', 'cereal', 'juice', 'coffee', 'tea', 'spices', 'vitamin', 'supplement', 'organic', 'gourmet'],
            'tools': ['drill', 'saw', 'hammer', 'wrench', 'tool', 'toolkit', 'screws', 'nails']
        }

    def extract_ipq(self, text):
        if pd.isna(text): return 1
        text_lower = str(text).lower()
        patterns = [
            r'ipq\s*[:=]?\s*(\d+)', r'pack\s*(?:of|quantity)\s*[:=]?\s*(\d+)',
            r'(\d+)\s*pieces?\s*(?:pack|set|bundle)', r'(\d+)\s*items?\s*(?:pack|set)',
            r'quantity\s*[:=]?\s*(\d+)', r'(\d+)\s*ct\b', r'(\d+)\s*count\b',
            r'(\d+)\s*units?\b', r'(\d+)\s*pcs?\b', r'set\s*of\s*(\d+)', r'(\d+)\s*pack\b'
        ]
        for pattern in patterns:
            match = re.search(pattern, text_lower)
            if match:
                qty = int(match.group(1))
                if 1 <= qty <= 1000: return qty
        return 1

    def extract_numerical_specs(self, text):
        if pd.isna(text): return {}
        text_lower = str(text).lower()
        features = {}

        storage_matches = re.findall(r'(\d+)\s*(?:gb|tb)', text_lower)
        if storage_matches: features['max_storage_gb'] = max([int(s) * (1000 if 'tb' in text_lower else 1) for s in storage_matches], default=0); features['has_storage'] = 1
        else: features['max_storage_gb'] = 0; features['has_storage'] = 0

        screen_matches = re.findall(r'(\d+\.?\d*)\s*(?:inch|"|\'\')', text_lower)
        if screen_matches: features['screen_size'] = max([float(s) for s in screen_matches], default=0); features['has_screen'] = 1
        else: features['screen_size'] = 0; features['has_screen'] = 0
        
        weight_kg = re.findall(r'(\d+\.?\d*)\s*kg', text_lower); weight_g = re.findall(r'(\d+\.?\d*)\s*g\b', text_lower); weight_lb = re.findall(r'(\d+\.?\d*)\s*(?:lb|pound)', text_lower)
        weights = [float(w) for w in weight_kg] + [float(w)/1000 for w in weight_g] + [float(w)*0.453592 for w in weight_lb]
        features['weight_kg'] = max(weights, default=0); features['has_weight'] = int(len(weights) > 0)

        oz = re.findall(r'(\d+\.?\d*)\s*(?:fl\s*oz|ounce)'); ml = re.findall(r'(\d+\.?\d*)\s*ml'); liters = re.findall(r'(\d+\.?\d*)\s*(?:liter|litre)')
        volumes = [float(o) for o in oz] + [float(m)/29.5735 for m in ml] + [float(l)*33.814 for l in liters]
        features['volume_oz'] = max(volumes, default=0); features['has_volume'] = int(len(volumes) > 0)

        dimensions_3d = re.findall(r'(\d+\.?\d*)\s*[x×]\s*(\d+\.?\d*)\s*[x×]\s*(\d+\.?\d*)', text_lower); dimensions_2d = re.findall(r'(\d+\.?\d*)\s*[x×]\s*(\d+\.?\d*)', text_lower)
        features['has_3d_dimensions'] = int(len(dimensions_3d) > 0); features['has_2d_dimensions'] = int(len(dimensions_2d) > 0)
        
        features['has_voltage'] = int(bool(re.search(r'\d+\s*v(?:olt)?', text_lower))); features['has_wattage'] = int(bool(re.search(r'\d+\s*w(?:att)?', text_lower)))
        
        servings = re.findall(r'(\d+)\s*(?:serving|count|ct|pieces?|pcs?)', text_lower)
        features['serving_count'] = max([int(s) for s in servings], default=0)
        
        return features

    def extract_text_features(self, text):
        if pd.isna(text): text = ""; return {}
        text_str = str(text)
        text_lower = text_str.lower()
        words = text_lower.split()
        features = {}
        
        features['text_length'] = len(text_str)
        features['word_count'] = len(words)
        features['char_count'] = len(text_str.replace(' ', ''))
        features['avg_word_length'] = features['char_count'] / max(1, features['word_count'])
        features['unique_word_ratio'] = len(set(words)) / max(1, features['word_count'])
        features['uppercase_ratio'] = sum(1 for c in text_str if c.isupper()) / max(1, len(text_str))
        features['number_count'] = len(re.findall(r'\d+', text_lower))
        features['price_mentions'] = len(re.findall(r'\$\s*\d+\.?\d{0,2}', text_lower))
        features['percentage_count'] = len(re.findall(r'\d+%', text_lower))
        
        features['has_specifications'] = int(bool(re.search(r'\d+\s*[x×]\s*\d+', text_lower)))
        features['has_special_chars'] = len(re.findall(r'[!@#$%^&*()_+\-=\[\]{};:"|,.<>?/\\]', text_str))
        features['has_url'] = int(bool(re.search(r'http[s]?://', text_lower)))
        
        features['has_warranty'] = int('warranty' in text_lower or 'guarantee' in text_lower)
        features['has_certified'] = int('certified' in text_lower or 'approved' in text_lower)
        features['is_new'] = int('brand new' in text_lower or ' new ' in text_lower)
        features['is_refurbished'] = int('refurbished' in text_lower or 'renewed' in text_lower)
        
        premium_materials = ['leather', 'metal', 'aluminum', 'stainless', 'premium', 'professional', 'pro', 'deluxe', 'luxury']
        features['has_premium_material'] = int(any(mat in text_lower for mat in premium_materials))
        
        return features

    def extract_brand_features(self, text):
        if pd.isna(text): return {'has_premium_brand': 0, 'brand_count': 0}
        text_lower = str(text).lower()
        brand_matches = sum(1 for brand in self.premium_brands if brand in text_lower)
        return {'has_premium_brand': int(brand_matches > 0), 'brand_count': min(brand_matches, 3)}

    def extract_category_features(self, text):
        if pd.isna(text): return {f'is_{cat}': 0 for cat in self.categories.keys()}
        text_lower = str(text).lower()
        features = {}
        for cat_name, keywords in self.categories.items():
            features[f'is_{cat_name}'] = int(any(kw in text_lower for kw in keywords))
        return features

    def clean_text(self, text):
        if pd.isna(text): return ""
        text = str(text).lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        if self.lemmatizer and self.stop_words:
            words = text.split()
            words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words and len(word) > 2]
            return ' '.join(words)
        return text

# -------------------- Ensemble Model Class --------------------
class ImprovedEnsemble:
    def __init__(self):
        self.models = {
            'xgb1': XGBRegressor(
                n_estimators=1000, learning_rate=0.01, max_depth=9, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.1, reg_lambda=0.1, random_state=42, tree_method='hist', n_jobs=-1
            ),
            'xgb2': XGBRegressor(
                n_estimators=1200, learning_rate=0.02, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.05, reg_lambda=0.15, random_state=123, tree_method='hist', n_jobs=-1
            ),
            'gbr': GradientBoostingRegressor(
                n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, random_state=42
            )
        }
    def fit(self, X, y):
        for name, model in self.models.items():
            print(f"      Training {name}...", end=" ")
            model.fit(X, y, verbose=False)
            print("Done")
    def predict(self, X):
        predictions = []
        for model in self.models.values():
            predictions.append(model.predict(X))
        weights = [0.45, 0.45, 0.10]
        return sum(w * p for w, p in zip(weights, predictions))

# -------------------- Main Pipeline --------------------
def main():
    print("Enhanced Text-Only Price Prediction")
    print("=" * 60)
    
    # Establish dynamic paths assuming script is in src/ and datasets are in data/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data')
    
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')
    output_path = os.path.join(data_dir, 'test_out.csv')
    
    # Load data with robust error handling
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print("Data loaded successfully")
    except pd.errors.ParserError as e:
        print(f"ParserError: {e}. Attempting to load with 'on_bad_lines'...")
        try:
            train_df = pd.read_csv(train_path, on_bad_lines='skip')
            test_df = pd.read_csv(test_path, on_bad_lines='skip')
            print("Data loaded successfully by skipping bad lines.")
        except Exception as e:
            print("Failed to load data. Please check file paths and integrity. Exiting.")
            sys.exit(1)
    except FileNotFoundError:
        print(f"Error: {train_path} or {test_path} not found. Ensure the data directory exists. Exiting.")
        sys.exit(1)
    
    print(f"Train: {train_df.shape}, Test: {test_df.shape}")
    
    # Fill missing values
    train_df['catalog_content'] = train_df['catalog_content'].fillna('')
    test_df['catalog_content'] = test_df['catalog_content'].fillna('')
    
    # Initialize feature engineer
    fe = EnhancedTextFeatureEngineer()
    
    print("\nFeature Engineering...")
    
    train_df['ipq'] = train_df['catalog_content'].apply(fe.extract_ipq)
    test_df['ipq'] = test_df['catalog_content'].apply(fe.extract_ipq)
    
    train_text_feats = train_df['catalog_content'].apply(fe.extract_text_features).apply(pd.Series)
    test_text_feats = test_df['catalog_content'].apply(fe.extract_text_features).apply(pd.Series)
    
    train_brand_feats = train_df['catalog_content'].apply(fe.extract_brand_features).apply(pd.Series)
    test_brand_feats = test_df['catalog_content'].apply(fe.extract_brand_features).apply(pd.Series)
    
    train_cat_feats = train_df['catalog_content'].apply(fe.extract_category_features).apply(pd.Series)
    test_cat_feats = test_df['catalog_content'].apply(fe.extract_category_features).apply(pd.Series)
    
    train_num_specs = train_df['catalog_content'].apply(fe.extract_numerical_specs).apply(pd.Series)
    test_num_specs = test_df['catalog_content'].apply(fe.extract_numerical_specs).apply(pd.Series)
    
    train_features = pd.concat([train_text_feats, train_brand_feats, train_cat_feats, train_num_specs], axis=1)
    test_features = pd.concat([test_text_feats, test_brand_feats, test_cat_feats, test_num_specs], axis=1)
    
    # Add IPQ
    train_features['ipq'] = train_df['ipq'].values
    test_features['ipq'] = test_df['ipq'].values
    
    # Process 'Value' and 'Unit' columns if they exist
    if 'Value' in train_df.columns:
        print("  - Processing Value and Unit columns...")
        train_df['Value'] = pd.to_numeric(train_df['Value'], errors='coerce').fillna(0)
        test_df['Value'] = pd.to_numeric(test_df['Value'], errors='coerce').fillna(0)
        
        train_features['value_number'] = train_df['Value'].values
        test_features['value_number'] = test_df['Value'].values

        train_unit = train_df['Unit'].fillna('None').astype(str).str.lower()
        test_unit = test_df['Unit'].fillna('None').astype(str).str.lower()
        
        for df, unit in [(train_features, train_unit), (test_features, test_unit)]:
            df['is_count_unit'] = unit.str.contains('count|ct|pack|piece|pc', case=False, na=False).astype(int)
            df['is_weight_unit'] = unit.str.contains('oz|ounce|lb|pound|g|kg|gram', case=False, na=False).astype(int)
            df['is_volume_unit'] = unit.str.contains('fl oz|fluid|ml|liter|litre|gallon', case=False, na=False).astype(int)
            
        train_features['value_x_ipq'] = train_features['value_number'] * train_features['ipq']
        test_features['value_x_ipq'] = test_features['value_number'] * test_features['ipq']
        
    print(f"Engineered {train_features.shape[1]} features")
    
    # Clean text for TF-IDF
    print("\nText Vectorization...")
    train_df['cleaned_text'] = train_df['catalog_content'].apply(fe.clean_text)
    test_df['cleaned_text'] = test_df['catalog_content'].apply(fe.clean_text)
    
    tfidf = TfidfVectorizer(
        min_df=5, max_df=0.8, max_features=5000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True
    )
    
    X_train_tfidf = tfidf.fit_transform(train_df['cleaned_text'])
    X_test_tfidf = tfidf.transform(test_df['cleaned_text'])
    print(f"TF-IDF: {X_train_tfidf.shape[1]} features")
    
    # Log transform numerical features to handle skew
    skewed_features = ['ipq', 'text_length', 'word_count', 'char_count', 'avg_word_length', 
                       'number_count', 'max_storage_gb', 'screen_size', 'weight_kg', 'volume_oz', 
                       'serving_count']
    if 'value_number' in train_features.columns: skewed_features.append('value_number')
    if 'value_x_ipq' in train_features.columns: skewed_features.append('value_x_ipq')

    for feat in skewed_features:
        if feat in train_features.columns:
            train_features[feat] = np.log1p(train_features[feat].fillna(0))
            test_features[feat] = np.log1p(test_features[feat].fillna(0))
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(train_features.fillna(0))
    X_test_num = scaler.transform(test_features.fillna(0))
    
    from scipy.sparse import hstack, csr_matrix
    X_train = hstack([X_train_tfidf, csr_matrix(X_train_num)])
    X_test = hstack([X_test_tfidf, csr_matrix(X_test_num)])
    
    y_train = train_df['price'].values
    y_train_log = np.log1p(y_train)
    
    print(f"\nFinal shape - Train: {X_train.shape}, Test: {X_test.shape}")
    
    print("\n5-Fold Cross-Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    smape_scores = []; oof_preds = np.zeros(len(y_train))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"\n   Fold {fold+1}/5:")
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val_true = y_train_log[train_idx], y_train[val_idx]
        
        model = ImprovedEnsemble()
        model.fit(X_tr, y_tr)
        
        val_preds_log = model.predict(X_val)
        val_preds = np.expm1(val_preds_log)
        val_preds = np.maximum(val_preds, 0.1)
        
        oof_preds[val_idx] = val_preds
        
        fold_smape = smape(y_val_true, val_preds)
        fold_mae = mean_absolute_error(y_val_true, val_preds)
        
        smape_scores.append(fold_smape)
        print(f"      SMAPE: {fold_smape:.4f} | MAE: ${fold_mae:.2f}")
        
        del model, X_tr, X_val, y_tr, y_val_true, val_preds_log, val_preds
        gc.collect()
    
    print(f"\nCross-Validation Results:")
    print(f"   Mean SMAPE: {np.mean(smape_scores):.4f} +/- {np.std(smape_scores):.4f}")
    print(f"   Best Fold:  {np.min(smape_scores):.4f}")
    print(f"   OOF SMAPE:  {smape(y_train, oof_preds):.4f}")
    
    print("\nTraining final model on full dataset...")
    final_model = ImprovedEnsemble()
    final_model.fit(X_train, y_train_log)
    
    print("\nGenerating predictions...")
    test_preds_log = final_model.predict(X_test)
    test_preds = np.expm1(test_preds_log)
    test_preds = np.maximum(test_preds, 0.1)
    
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_preds
    })
    
    submission.to_csv(output_path, index=False)
    
    print(f"\nSubmission saved: {output_path}")
    print("\nPrediction Statistics:")
    print(f"   Min:    ${test_preds.min():.2f}")
    print(f"   Max:    ${test_preds.max():.2f}")
    print(f"   Mean:   ${test_preds.mean():.2f}")
    print(f"   Median: ${np.median(test_preds):.2f}")
    print(f"   Std:    ${test_preds.std():.2f}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")

if __name__ == "__main__":
    main()