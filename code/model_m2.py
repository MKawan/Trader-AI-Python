# Importando bibliotecas necessárias
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt

# Lendo o arquivo CSV no Kaggle
# Substitua pelo caminho real do seu arquivo
df = pd.read_csv('/kaggle/input/msft-price-dataset-all-timeframe/MSFT_1min.csv')

# Convertendo a coluna datetime para o formato datetime
df['datetime'] = pd.to_datetime(df['datetime'])

# Ordenando os dados por data
df = df.sort_values('datetime')

# Selecionando as features numéricas
features = ['open', 'high', 'low', 'close', '% change']
data = df[features].values

# Normalizando os dados
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length, 3])  # Prevendo apenas o 'close'
    return np.array(X), np.array(y)

# Parâmetros
sequence_length = 5  # Número de timesteps
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# Criando sequências de treinamento e teste
X_train, y_train = create_sequences(train_data, sequence_length)
X_test, y_test = create_sequences(test_data, sequence_length)

# Criando o modelo LSTM
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(sequence_length, len(features))),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)  # Saída para 'close'
])

# Compilando o modelo
model.compile(optimizer='adam', loss='mse')

# Treinando o modelo
history = model.fit(X_train, y_train, 
                   epochs=50, 
                   batch_size=32, 
                   validation_split=0.1,
                   verbose=1)

# Salvando o modelo em formato .h5
model.save('/kaggle/working/modelo_msft.h5')
print("Modelo salvo como 'modelo_msft.h5'")

# Salvando o scaler para uso futuro
import joblib
joblib.dump(scaler, '/kaggle/working/scaler_msft.pkl')
print("Scaler salvo como 'scaler_msft.pkl'")

# Avaliação rápida no conjunto de teste
predictions = model.predict(X_test)

# Desnormalizando as previsões
predictions_full = np.zeros((predictions.shape[0], len(features)))
predictions_full[:, 3] = predictions[:, 0]
predictions_denorm = scaler.inverse_transform(predictions_full)[:, 3]

y_test_full = np.zeros((y_test.shape[0], len(features)))
y_test_full[:, 3] = y_test
y_test_denorm = scaler.inverse_transform(y_test_full)[:, 3]

# Plotando resultados
plt.figure(figsize=(12, 6))
plt.plot(y_test_denorm, label='Valores Reais')
plt.plot(predictions_denorm, label='Previsões')
plt.title('Previsões vs Valores Reais')
plt.xlabel('Tempo')
plt.ylabel('Preço de Fechamento')
plt.legend()
plt.show()

# Calculando MAE
mae = np.mean(np.abs(predictions_denorm - y_test_denorm))
print(f'Mean Absolute Error: {mae}')