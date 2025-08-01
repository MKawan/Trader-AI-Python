import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])  # Sequência de entrada
        y.append(data[i + seq_length])    # Próxima amostra como alvo (open, high, low, close)
    return np.array(X), np.array(y)

# Carregar os dados de treinamento
df = pd.read_csv('/kaggle/input/msft-price-dataset-all-timeframe/MSFT_1min.csv')

# Selecionar colunas relevantes (sem % change)
data = df[['open', 'high', 'low', 'close']].values

# Normalizar os dados
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Criar sequências (janela de 120 minutos = 2 horas)
seq_length = 120
X, y = create_sequences(scaled_data, seq_length)

# Dividir os dados (80% treino, 20% validação, sem embaralhar)
train_size = int(len(X) * 0.8)
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]

# Criar o modelo LSTM profundo com camada Input explícita
model = keras.Sequential([
    keras.layers.Input(shape=(seq_length, 4)),  # Ajustado para 4 colunas
    keras.layers.LSTM(256, activation='relu', return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(128, activation='relu', return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(64, activation='relu', return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(32, activation='relu'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(4, activation='linear')  # Saída: open, high, low, close
])

# Compilar o modelo com otimizador ajustado
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0003), 
              loss='mse', 
              metrics=['mae'])

# Early stopping para evitar épocas desnecessárias
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_mae',  # Monitorar o MAE de validação
    patience=20, 
    mode='min',  # Parar quando o MAE parar de diminuir
    restore_best_weights=True
)

# Checkpoint para salvar o melhor modelo
checkpoint = keras.callbacks.ModelCheckpoint(
    '/kaggle/working/best_model.keras', 
    monitor='val_mae', 
    mode='min',
    save_best_only=True
)

# Treinar o modelo
history = model.fit(
    X_train, 
    y_train, 
    epochs=150, 
    batch_size=32, 
    validation_data=(X_val, y_val), 
    callbacks=[early_stopping, checkpoint], 
    verbose=1
)

# Verificar a "precisão" com base no MAE de validação
# Como é um problema de regressão, usamos o MAE final de validação
final_val_mae = min(history.history['val_mae'])  # Menor MAE de validação alcançado

# Considerando que MAE baixo indica alta precisão, definimos um limiar
# Vamos assumir que um MAE < 0.15 (15% de erro relativo normalizado) equivale a >= 85% de "precisão"
mae_threshold = 0.15

if final_val_mae <= mae_threshold:
    model.save('/kaggle/working/intraday_model_lstm_v11.keras', save_format='keras_v3')
    print(f"Modelo salvo com sucesso em '/kaggle/working/intraday_model_lstm_v11.keras' (MAE de validação: {final_val_mae:.4f})")
else:
    print(f"Precisão insuficiente (MAE de validação: {final_val_mae:.4f}), ajuste o modelo e treine novamente.")
