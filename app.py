import streamlit as st
import yfinance as yf
import torch
import torch.nn as nn
import pickle

# --- Definição do modelo ---
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# --- Carregar modelo e scaler ---
model = StockLSTM()
model.load_state_dict(torch.load("model/stock_lstm_model.pth", map_location=torch.device('cpu')))
model.eval()

with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# --- Interface ---
st.title("📊 Predição de Preços de Ações (PyTorch + LSTM)")

st.markdown("Selecione uma ação popular para prever o próximo preço:")

ticker_map = {
    "Apple (AAPL)": "AAPL",
    "Tesla (TSLA)": "TSLA",
    "Microsoft (MSFT)": "MSFT",
    "Google (GOOG)": "GOOG",
    "Amazon (AMZN)": "AMZN",
    "NVIDIA (NVDA)": "NVDA",
    "Meta (META)": "META",
}

selected = st.selectbox("Escolha a empresa:", list(ticker_map.keys()))
ticker = ticker_map[selected]

if st.button("Prever preço"):
    with st.spinner("🔄 Baixando dados e gerando previsão..."):
        # --- Download e processamento ---
        data = yf.download(ticker, start="2015-01-01", end="2025-01-01")
        close_data = data[['Close']].dropna()

        scaled_data = scaler.transform(close_data)
        last_60_days = scaled_data[-60:]

        X_test = torch.tensor(last_60_days, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            predicted_scaled = model(X_test).numpy()

        predicted_price = scaler.inverse_transform(predicted_scaled)

    st.success("✅ Previsão concluída!")
    st.subheader(f"💰 Preço previsto para o próximo dia ({ticker}): ${predicted_price[0][0]:.2f}")

    st.markdown("### 📈 Histórico de preços")
    st.line_chart(close_data['Close'], use_container_width=True)
