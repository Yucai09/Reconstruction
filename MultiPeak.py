import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error
import optuna
import os
import pickle

# -----------------------
# User-Defined Parameters
# -----------------------
INPUT_FEATURES_END_ROW = n  # End row for input features (rows 2 to n)
OUTPUT_FEATURES_ROWS = m  # Number of rows for output features (rows n+1 to n+m)

# -----------------------
# Reproducibility Settings
# -----------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------
# Device Configuration
# -----------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==================================================
# Data Loading and Processing
# ==================================================
train_df = pd.read_excel('Training.xlsx', header=None)
test_df = pd.read_excel('Testing.xlsx', header=None)

# Extract input features (assuming rows 2-72), output (assuming 1600 rows after row 72), each column is a sample
X_train_arr = train_df.iloc[1:INPUT_FEATURES_END_ROW, 1:].values
# Extract output (1600 rows), shape (1600, N_samples)
y_train_arr = train_df.iloc[INPUT_FEATURES_END_ROW:INPUT_FEATURES_END_ROW + OUTPUT_FEATURES_ROWS, 1:].values

# After transpose, shape becomes (N_samples, 36) and (N_samples, 1600)
X_train = X_train_arr.T
y_train = y_train_arr.T

# Same for test set
X_test_arr = test_df.iloc[1:INPUT_FEATURES_END_ROW, 1:].values
y_test_arr = test_df.iloc[INPUT_FEATURES_END_ROW:INPUT_FEATURES_END_ROW + OUTPUT_FEATURES_ROWS, 1:].values

X_test = X_test_arr.T
y_test = y_test_arr.T

# ==================================================
# Standardization
# ==================================================
scaler_X = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# ==================================================
# CNN Input Reshape: (samples, channels=1, length)
# ==================================================
X_train_scaled = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_scaled = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32).to(device)

# -----------------------
# Prepare folder for saving models
# -----------------------
model_dir = f'saved_models'
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# ==================================================
# Define CNN Model
# ==================================================
class CNNModel(nn.Module):
    def __init__(self, input_length, filters, kernel_size, pool_size, dense_units, dropout_rate, output_dim=OUTPUT_FEATURES_ROWS):
        super(CNNModel, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=filters, kernel_size=kernel_size)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(in_channels=filters, out_channels=filters, kernel_size=kernel_size)
        self.relu2 = nn.ReLU()

        self.conv3 = nn.Conv1d(in_channels=filters, out_channels=filters, kernel_size=kernel_size)
        self.relu3 = nn.ReLU()

        self.pool = nn.MaxPool1d(kernel_size=pool_size)
        conv_output_length = self.compute_conv_output_length(input_length, kernel_size, pool_size, conv_layers=3)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(filters * conv_output_length, dense_units)
        self.relu_fc = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, output_dim)  # Output dimension is user-defined

    @staticmethod
    def compute_conv_output_length(input_length, kernel_size, pool_size, conv_layers):
        length_after_conv = input_length - (kernel_size - 1) * conv_layers
        length_after_pool = (length_after_conv - (pool_size - 1) - 1) // pool_size + 1
        return length_after_pool

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.relu2(x)

        x = self.conv3(x)
        x = self.relu3(x)

        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.fc2(x)
        return x

# ==================================================
# Training and Validation Functions
# ==================================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, criterion):
    model.eval()
    losses = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            losses.append(loss.item())
    return np.mean(losses)

def create_dataloaders(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, batch_size):
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

# ==================================================
# Optuna Objective Function
# ==================================================

def objective(trial, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, scaler_y):
    filters = trial.suggest_categorical('filters', [32, 64, 128])
    kernel_size = trial.suggest_int('kernel_size', 2, 5)
    pool_size = trial.suggest_int('pool_size', 2, 4)
    dense_units = trial.suggest_int('dense_units', 100, 300)
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5)
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    input_length = X_train_tensor.shape[-1]
    model = CNNModel(input_length, filters, kernel_size, pool_size, dense_units, dropout_rate).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_loader, val_loader = create_dataloaders(X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, batch_size)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    best_val_loss = float('inf')
    patience = 20
    epochs_no_improve = 0
    num_epochs = 200
    best_model_state = None

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss = evaluate(model, val_loader, criterion)
        scheduler.step()

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_model_state:
        model.load_state_dict(best_model_state)

    model.eval()
    y_pred_list = []
    with torch.no_grad():
        for i in range(len(X_val_tensor)):
            X_sample = X_val_tensor[i].unsqueeze(0)
            pred = model(X_sample).cpu().numpy()
            y_pred_list.append(pred[0])
    y_pred_scaled = np.array(y_pred_list)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_val_actual = scaler_y.inverse_transform(y_val_tensor.cpu().numpy())
    mse = mean_squared_error(y_val_actual, y_pred)
    return mse

study = optuna.create_study(
    direction='minimize',
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
    sampler=optuna.samplers.TPESampler(n_startup_trials=10)
)
study.optimize(lambda trial: objective(trial, X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, scaler_y),
               n_trials=30)

best_trial = study.best_trial
best_params = best_trial.params
best_filters = best_params['filters']
best_kernel_size = best_params['kernel_size']
best_pool_size = best_params['pool_size']
best_dense_units = best_params['dense_units']
best_dropout_rate = best_params['dropout_rate']
best_learning_rate = best_params['learning_rate']
best_batch_size = best_params['batch_size']
best_weight_decay = best_params['weight_decay']

input_length = X_train_tensor.shape[-1]
model = CNNModel(input_length, best_filters, best_kernel_size, best_pool_size,
                 best_dense_units, best_dropout_rate).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=best_learning_rate, weight_decay=best_weight_decay)
train_loader, val_loader = create_dataloaders(X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor,
                                              best_batch_size)
scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

best_val_loss = float('inf')
patience = 20
epochs_no_improve = 0
num_epochs = 200
best_model_state = None

for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss = evaluate(model, val_loader, criterion)
    scheduler.step()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_state = model.state_dict()
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        break

if best_model_state:
    model.load_state_dict(best_model_state)

# Save model and scalers
model_filename = os.path.join(model_dir, f"model_output.pt")
torch.save(model.state_dict(), model_filename)

scaler_X_filename = os.path.join(model_dir, "scaler_X.pkl")
with open(scaler_X_filename, 'wb') as f:
    pickle.dump(scaler_X, f)
scaler_y_filename = os.path.join(model_dir, "scaler_y.pkl")
with open(scaler_y_filename, 'wb') as f:
    pickle.dump(scaler_y, f)

# Predict on test set
model.eval()
y_pred_list = []
with torch.no_grad():
    for i in range(len(X_test_tensor)):
        X_sample = X_test_tensor[i].unsqueeze(0)
        pred = model(X_sample).cpu().numpy()
        y_pred_list.append(pred[0])
y_pred_scaled = np.array(y_pred_list)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_pred = np.maximum(y_pred, 0)  # Post-processing: clip negative values to 0

# Evaluate and save results
test_mse = mean_squared_error(scaler_y.inverse_transform(y_test_tensor.cpu().numpy()), y_pred)
print(f"Test MSE: {test_mse:.6f}")

out_df = pd.DataFrame(y_pred)
out_df.to_excel("Prediction.xlsx", index=False)