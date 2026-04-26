import joblib
import pandas as pd

def load_models():
    # Load the saved models AND the label encoder translator
    clf = joblib.load('models/traffic_classifier.pkl')
    reg = joblib.load('models/time_regressor.pkl')
    le = joblib.load('models/label_encoder.pkl')
    return clf, reg, le

def make_prediction(input_dict):
    clf, reg, le = load_models()
    
    # Convert single input into a dataframe
    df = pd.DataFrame([input_dict])
    
    # Generate predictions
    traffic_pred_num = clf.predict(df)[0]
    
    # Translate the number back to text using the encoder
    traffic_pred = le.inverse_transform([traffic_pred_num])[0]
    
    time_pred = reg.predict(df)[0]
    
    return traffic_pred, time_pred