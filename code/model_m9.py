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

# Carregar os dados (assumindo que o CSV tem 8 anos de dados)
df = pd.read_csv('/path/to/your/8years_intraday_1min.csv')  # Atualize o caminho

# Remover colunas desnecessárias (ajuste conforme seu CSV)
df = df.drop(columns=['datetime', '% change'], errors='ignore')  # 'errors=ignore' se a coluna não existir

# Selecionar as colunas relevantes
data = df[['open', 'high', 'low', 'close']].values

# Normalizar os dados
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Criar sequências (janela de 60 minutos para capturar mais contexto)
seq_length = 60
X, y = create_sequences(scaled_data, seq_length)

# Dividir os dados: 80% treino, 20% teste (ou use os últimos 12 meses como teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar o modelo LSTM mais robusto
model = keras.Sequential([
    keras.layers.LSTM(256, activation='relu', input_shape=(seq_length, 4), return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(128, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(4, activation='linear')  # Saída: open, high, low, close
])

# Compilar o modelo
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001), loss='mse', metrics=['mae'])

# Early stopping para evitar overfitting
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Treinar o modelo
history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_data=(X_test, y_test), 
                    callbacks=[early_stopping], verbose=1)

# Avaliar o modelo
loss, mae = model.evaluate(X_test, y_test)
accuracy = 1 - mae
print(f'Erro médio absoluto: {mae:.4f}')
print(f'Precisão aproximada: {accuracy:.4%}')

# Salvar o modelo
if accuracy >= 0.85:
    model.save('/path/to/intraday_model_lstm_v3.h5', save_format='h5')
    print("Modelo salvo com sucesso!")
else:
    print("Precisão insuficiente, ajuste o modelo e treine novamente.")
