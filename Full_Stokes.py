import pandas as pd
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import os
import pickle

# -----------------------
# Device Configuration
# -----------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------
# Configuration Parameters
# -----------------------
TARGET1_RANGES = list(range(480, 701, 20))  # 12 standard ranges for Target 1
RANGE_TOLERANCE = 10  # Range tolerance (±10)

# -----------------------
# Data Loading
# -----------------------
train_df = pd.read_excel('Training.xlsx', header=None)
test_df = pd.read_excel('Testing.xlsx', header=None)

# Extract features (transpose)
X_train = train_df.iloc[4:, 1:].values.astype(float).T
X_test = test_df.iloc[4:, 1:].values.astype(float).T

# Standardize features
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# Prepare model directory
model_dir = 'pretrained_range_models'
os.makedirs(model_dir, exist_ok=True)

# Save feature scaler
with open(f'{model_dir}/scaler_X.pkl', 'wb') as f:
    pickle.dump(scaler_X, f)

# -----------------------
# Helper Functions
# -----------------------
def find_best_range_for_prediction(predicted_value, ranges=TARGET1_RANGES):
    """Find the closest standard range based on the predicted value."""
    distances = [abs(predicted_value - range_val) for range_val in ranges]
    best_range = ranges[np.argmin(distances)]
    return best_range

def get_samples_in_range(y_values, target_range, tolerance=RANGE_TOLERANCE):
    """Get mask for samples within the specified range."""
    lower_bound = target_range - tolerance
    upper_bound = target_range + tolerance
    mask = (y_values >= lower_bound) & (y_values <= upper_bound)
    return mask

# -----------------------
# Stage 1: Train Target 1 Model
# -----------------------
# Extract target 1 data
y_train_1 = train_df.iloc[0, 1:].values.astype(float)
y_test_1 = test_df.iloc[0, 1:].values.astype(float)

# Standardize target 1
scaler_y1 = StandardScaler()
y_train_1_scaled = scaler_y1.fit_transform(y_train_1.reshape(-1, 1)).flatten()
y_test_1_scaled = scaler_y1.transform(y_test_1.reshape(-1, 1)).flatten()

# Train target 1 model
reg_target1 = TabPFNRegressor(device=str(device))
reg_target1.fit(X_train_scaled, y_train_1_scaled)

# Predict target 1
y_pred_1_scaled = reg_target1.predict(X_test_scaled)
y_pred_1 = scaler_y1.inverse_transform(y_pred_1_scaled.reshape(-1, 1)).flatten()

# Evaluate and save target 1 model
mse_1 = mean_squared_error(y_test_1, y_pred_1)
with open(f'{model_dir}/target1_model.pkl', 'wb') as f:
    pickle.dump(reg_target1, f)
with open(f'{model_dir}/target1_scaler.pkl', 'wb') as f:
    pickle.dump(scaler_y1, f)

# -----------------------
# Stage 2: Pre-train Models for Other Targets for Each Standard Range
# -----------------------
# Pre-train range models for each other target
other_targets = [2, 3, 4]  # targets 2-4
range_models = {}  # Store all range models

for target_idx in other_targets:
    target_name = f"Target_{target_idx}"
    
    # Extract target data
    y_train_target = train_df.iloc[target_idx-1, 1:].values.astype(float)
    
    # Train model for each range
    target_range_models = {}
    
    for target_range in TARGET1_RANGES:
        # Get training samples within this range
        mask = get_samples_in_range(y_train_1, target_range)
        
        # Filter training data
        X_range = X_train_scaled[mask]
        y_range = y_train_target[mask]
        
        # Standardize target data for this range
        scaler_range = StandardScaler()
        y_range_scaled = scaler_range.fit_transform(y_range.reshape(-1, 1)).flatten()
        
        # Train model for this range
        reg_range = TabPFNRegressor(device=str(device))
        reg_range.fit(X_range, y_range_scaled)
        
        # Save model and scaler
        target_range_models[target_range] = {
            'model': reg_range,
            'scaler': scaler_range
        }
    
    # Save all range models for this target
    range_models[target_name] = target_range_models
    
    # Save to file
    with open(f'{model_dir}/{target_name.lower()}_range_models.pkl', 'wb') as f:
        pickle.dump(target_range_models, f)

# -----------------------
# Stage 3: Use Pre-trained Models for Prediction
# -----------------------
results = {
    'Actual_Target_1': y_test_1,
    'Predicted_Target_1': y_pred_1,
    'Error_Target_1': np.abs(y_test_1 - y_pred_1)
}

for target_idx in other_targets:
    target_name = f"Target_{target_idx}"
    
    # Get actual values
    y_test_target = test_df.iloc[target_idx-1, 1:].values.astype(float)
    
    # Predict using pre-trained models
    y_pred_range_based = []
    used_ranges = []
    
    for test_sample_idx in range(len(y_pred_1)):
        # Select best range based on target 1 prediction
        target1_pred = y_pred_1[test_sample_idx]
        best_range = find_best_range_for_prediction(target1_pred)
        used_ranges.append(best_range)
        
        # Get corresponding pre-trained model
        range_model_info = range_models[target_name][best_range]
        model = range_model_info['model']
        scaler = range_model_info['scaler']
        
        # Predict
        y_pred_scaled = model.predict(X_test_scaled[test_sample_idx:test_sample_idx+1])
        y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()[0]
        
        y_pred_range_based.append(y_pred)
    
    y_pred_range_based = np.array(y_pred_range_based)
    mse_range_based = mean_squared_error(y_test_target, y_pred_range_based)
    
    # Save results
    results[f'Actual_{target_name}'] = y_test_target
    results[f'Predicted_{target_name}'] = y_pred_range_based
    results[f'Error_{target_name}'] = np.abs(y_test_target - y_pred_range_based)
    results[f'Used_Range_{target_name}'] = used_ranges

# -----------------------
# Results Summary and Saving
# -----------------------
# Create results DataFrame
df_results = pd.DataFrame(results)

# Performance summary
performance_summary = []
performance_summary.append({
    'Target': 'Target_1',
    'MSE': mse_1
})

for target_idx in other_targets:
    target_name = f"Target_{target_idx}"
    mse_range = mean_squared_error(results[f'Actual_{target_name}'], results[f'Predicted_{target_name}'])
    
    performance_summary.append({
        'Target': target_name,
        'MSE': mse_range
    })

# Save results
output_file = 'TabPFN_PretrainedRangeModels_Results.xlsx'
df_results.to_excel(output_file, index=False)

df_performance = pd.DataFrame(performance_summary)
performance_file = 'RangeModels_Performance.xlsx'
df_performance.to_excel(performance_file, index=False)

# Print final performance summary
print("\nPerformance Summary:")
for perf in performance_summary:
    print(f"{perf['Target']}: MSE = {perf['MSE']:.6f}")