import pandas as pd
import joblib
import os
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error
from data_preprocessing import get_preprocessor

def train_and_save_models():
    print("Loading real Kaggle data...")
    df = pd.read_csv('data/urban_traffic_congestion_travel_time.csv')
    
    # Extract Hour and Day from the date_time column
    df['date_time'] = pd.to_datetime(df['date_time'])
    df['Hour_of_Day'] = df['date_time'].dt.hour
    df['Day_of_Week'] = df['date_time'].dt.dayofweek
    
    X = df[['city_zone', 'road_type', 'Hour_of_Day', 'Day_of_Week', 'weather_condition', 'accident_reported']]
    
    # --- FIX: Convert string labels to numbers so Early Stopping can do math ---
    le = LabelEncoder()
    y_class = le.fit_transform(df['congestion_level'])
    
    y_reg = df['travel_time_minutes']

    X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42
    )

    preprocessor = get_preprocessor()
    
    # Upgraded Deep Learning Architecture
    clf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), 
            max_iter=2000,                    
            early_stopping=True,              
            verbose=True, 
            random_state=42
        ))
    ])
    
    reg_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), 
            max_iter=2000, 
            early_stopping=True,              
            verbose=True, 
            random_state=42
        ))
    ])

    print("\n" + "="*50)
    print("🧠 TRAINING PRO CLASSIFICATION NEURAL NETWORK")
    print("="*50)
    clf_pipeline.fit(X_train, yc_train)
    
    print("\n" + "="*50)
    print("⏱️ TRAINING PRO TRAVEL TIME REGRESSION NEURAL NETWORK")
    print("="*50)
    reg_pipeline.fit(X_train, yr_train)

    # Evaluate the Neural Networks
    clf_preds = clf_pipeline.predict(X_test)
    reg_preds = reg_pipeline.predict(X_test)
    
    print("\n" + "="*50)
    print("📊 FINAL PRO MODEL PERFORMANCE")
    print(f"Classification Accuracy: {accuracy_score(yc_test, clf_preds):.2f}")
    print(f"Regression Mean Absolute Error: {mean_absolute_error(yr_test, reg_preds):.2f} minutes")
    print("="*50)

    # Save Models and the Label Encoder!
    os.makedirs('models', exist_ok=True)
    joblib.dump(clf_pipeline, 'models/traffic_classifier.pkl')
    joblib.dump(reg_pipeline, 'models/time_regressor.pkl')
    joblib.dump(le, 'models/label_encoder.pkl') # Save the translator
    print("\n✅ Pro Deep Learning Models saved successfully in 'models/' folder.")

if __name__ == "__main__":
    train_and_save_models()