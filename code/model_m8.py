import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])  # Sequência de entrada
        y.append(data[i + seq_length])    # Próxima amostra como alvo
    return np.array(X), np.array(y)

# Carregar os dados do CSV
df = pd.read_csv('/kaggle/input/msft-price-dataset-all-timeframe/MSFT_1min.csv')

# Remover colunas desnecessárias
df = df.drop(columns=['datetime', '% change'])

# Selecionar as colunas relevantes
data = df[['open', 'high', 'low', 'close']].values

# Normalizar os dados usando StandardScaler
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Criar sequências (ex.: 30 minutos anteriores para prever o próximo minuto)
seq_length = 30
X, y = create_sequences(scaled_data, seq_length)

# Dividir os dados em treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar o modelo LSTM
model = keras.Sequential([
    keras.layers.LSTM(128, activation='relu', input_shape=(seq_length, 4), return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(64, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(4, activation='linear')  # Saída com 4 colunas: open, high, low, close
])

# Compilar o modelo
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss='mse', metrics=['mae'])

# Treinar o modelo com early stopping
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), 
                    callbacks=[early_stopping], verbose=1)

# Avaliar o modelo
loss, mae = model.evaluate(X_test, y_test)
accuracy = 1 - mae  # Aproximação para precisão

print(f'Erro médio absoluto: {mae:.4f}')
print(f'Precisão aproximada: {accuracy:.4%}')

# Salvar o modelo se atingir a precisão mínima
if accuracy >= 0.85:
    model.save('/kaggle/working/intraday_model_lstm_v1.h5', save_format='h5')
    print("Modelo salvo com sucesso!")
else:
    print("Precisão insuficiente, ajuste o modelo e treine novamente.")
