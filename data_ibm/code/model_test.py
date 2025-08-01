import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# Carregando os dados do arquivo CSV
# Substitua 'seu_arquivo.csv' pelo nome real do seu arquivo
df = pd.read_csv('/kaggle/input/data-imb/arquivo_imb_2023-01_2024-03.csv')

# Convertendo a coluna timestamp para datetime e definindo como índice
df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)

# Visualização dos dados históricos
plt.figure(figsize=(16,8))
plt.title('Historical Price')
plt.plot(df['close'])
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price', fontsize=18)
plt.show()

# Preparação dos dados
data = df.filter(['close'])
df_array = np.array(data).reshape(-1,1)

# Normalização dos dados
scaler = MinMaxScaler(feature_range=(0,1))
scaled_df = scaler.fit_transform(df_array)

# Divisão dos dados em treinamento (80%) e teste (20%)
training_data_len = math.ceil(len(scaled_df) * 0.8)

# Preparação dos dados de treinamento
train_data = scaled_df[0:training_data_len, :]
x_train = []
y_train = []

# Definindo o tamanho da janela
window_size = 4  # Pode ser ajustado conforme o tamanho do seu dataset
for i in range(window_size, len(train_data)):
    x_train.append(train_data[i-window_size:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Criação do modelo LSTM
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

# Compilação e treinamento do modelo
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(x_train, y_train, batch_size=1, epochs=2)

# Preparação dos dados de teste
test_data = scaled_df[training_data_len - window_size:, :]
x_test = []
y_test = df_array[training_data_len:, :]

for i in range(window_size, len(test_data)):
    x_test.append(test_data[i-window_size:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Predições
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

# Cálculo do RMSE
rmse = np.sqrt(np.mean((predictions - y_test)**2))
print(f'RMSE: {rmse}')

# Visualização dos resultados
train = data[:training_data_len]
val = data[training_data_len:].copy()
val['predictions'] = predictions

plt.figure(figsize=(16,8))
plt.title('Model Predictions')
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price', fontsize=18)
plt.plot(train['close'])
plt.plot(val[['close', 'predictions']])
plt.legend(['Train', 'Actual', 'Predictions'], loc='lower right')
plt.show()

# Visualização apenas dos dados de teste vs predições
test = df[training_data_len:]
plt.figure(figsize=(16,8))
plt.title('Test Data vs Predictions')
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price', fontsize=18)
plt.plot(test['close'])
plt.plot(val['predictions'])
plt.legend(['Test', 'Predictions'], loc='lower right')
plt.show()