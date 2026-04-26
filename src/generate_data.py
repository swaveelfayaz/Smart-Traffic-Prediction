import pandas as pd
import numpy as np
import os

def generate_traffic_data(num_samples=5000):
    np.random.seed(42)
    
    sources = ['Downtown', 'Suburbs', 'Airport', 'Business District', 'University']
    destinations = ['Downtown', 'Suburbs', 'Airport', 'Business District', 'University']
    weather_conds = ['Clear', 'Rain', 'Snow', 'Fog']
    
    data = {
        'Source': np.random.choice(sources, num_samples),
        'Destination': np.random.choice(destinations, num_samples),
        'Distance_km': np.round(np.random.uniform(2.0, 50.0, num_samples), 1),
        'Hour_of_Day': np.random.randint(0, 24, num_samples),
        'Day_of_Week': np.random.randint(0, 7, num_samples),
        'Weather': np.random.choice(weather_conds, num_samples, p=[0.6, 0.2, 0.1, 0.1])
    }
    
    df = pd.DataFrame(data)
    
    # Introduce some missing values to test our preprocessing pipeline
    df.loc[np.random.choice(df.index, 50), 'Distance_km'] = np.nan
    
    # Logic to calculate travel time and traffic
    travel_times = []
    traffic_levels = []
    
    for _, row in df.iterrows():
        # Base time assuming 40 km/h average speed
        base_time = (row['Distance_km'] / 40) * 60 
        multiplier = 1.0
        
        # Peak hours (8-10 AM, 5-7 PM)
        if row['Hour_of_Day'] in [8, 9, 10, 17, 18, 19]:
            multiplier += 0.8
        
        # Weekend adjustment
        if row['Day_of_Week'] >= 5:
            multiplier -= 0.2
            
        # Weather adjustments
        if row['Weather'] == 'Rain': multiplier += 0.3
        elif row['Weather'] == 'Snow': multiplier += 0.6
        elif row['Weather'] == 'Fog': multiplier += 0.4
            
        final_time = base_time * multiplier
        travel_times.append(final_time)
        
        # Classify traffic based on the multiplier
        if multiplier <= 1.1:
            traffic_levels.append('Low')
        elif multiplier <= 1.6:
            traffic_levels.append('Medium')
        else:
            traffic_levels.append('High')
            
    df['Travel_Time_min'] = np.round(travel_times, 0)
    df['Traffic_Congestion'] = traffic_levels
    
    # Save to data folder
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/traffic_data.csv', index=False)
    print("Synthetic dataset generated successfully at 'data/traffic_data.csv'")

if __name__ == "__main__":
    generate_traffic_data()