import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import pickle
import os

# --- Configurações ---
TICKER = "AAPL"
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"
LOOK_BACK = 60
EPOCHS = 20
BATCH_SIZE = 32
LR = 0.001

os.makedirs("model", exist_ok=True)

# --- Download dos dados ---
data = yf.download(TICKER, start=START_DATE, end=END_DATE)
data = data[['Close']].dropna()

# --- Normalização ---
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# --- Criar dataset ---
def create_dataset(dataset, look_back=60):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i - look_back:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X, y = create_dataset(scaled_data, LOOK_BACK)

X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # [samples, look_back, 1]
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

# --- Dividir treino e validação ---
train_size = int(len(X) * 0.8)
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]

# --- Modelo LSTM ---
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # último estado oculto
        out = self.fc(out)
        return out

model = StockLSTM()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# --- Treinamento ---
for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Train Loss: {loss.item():.6f} | Val Loss: {val_loss:.6f}")

# --- Salvar modelo e scaler ---
torch.save(model.state_dict(), "model/stock_lstm_model.pth")
with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Modelo treinado e salvo com sucesso!")