import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, LSTM

# Carregando os dados do arquivo CSV
df = pd.read_csv('seu_arquivo.csv')

# Convertendo a coluna timestamp para datetime e definindo como índice
df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)

# Preparação dos dados
data = df.filter(['close'])
df_array = np.array(data).reshape(-1,1)

# Normalização dos dados
scaler = MinMaxScaler(feature_range=(0,1))
scaled_df = scaler.fit_transform(df_array)

# Divisão dos dados em treinamento (80%) e teste (20%)
training_data_len = math.ceil(len(scaled_df) * 0.8)

# Preparação dos dados de treinamento
window_size = 4  # Ajuste conforme necessário
train_data = scaled_df[0:training_data_len, :]
x_train = []
y_train = []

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
model.fit(x_train, y_train, batch_size=1, epochs=20)

# Salvando o modelo em formato .keras
model.save('stock_prediction_model.keras')

# Salvando o scaler para uso futuro
np.save('scaler_params.npy', [scaler.scale_, scaler.min_])

# Testando o modelo
test_data = scaled_df[training_data_len - window_size:, :]
x_test = []
y_test = df_array[training_data_len:, :]

for i in range(window_size, len(test_data)):
    x_test.append(test_data[i-window_size:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

# Cálculo do RMSE
rmse = np.sqrt(np.mean((predictions - y_test)**2))
print(f'RMSE: {rmse}')

# Visualização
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

# Exemplo de como usar o modelo salvo para novas previsões
def make_prediction(new_data, model_path='stock_prediction_model.keras', scaler_params='scaler_params.npy'):
    # Carregar o modelo
    loaded_model = load_model(model_path)
    
    # Carregar os parâmetros do scaler
    scale_, min_ = np.load(scaler_params, allow_pickle=True)
    loaded_scaler = MinMaxScaler(feature_range=(0,1))
    loaded_scaler.scale_ = scale_
    loaded_scaler.min_ = min_
    
    # Preparar os novos dados (assumindo que new_data é uma lista ou array de preços de fechamento)
    new_data_array = np.array(new_data).reshape(-1, 1)
    scaled_new_data = loaded_scaler.transform(new_data_array)
    
    # Usar os últimos window_size valores para previsão
    if len(scaled_new_data) >= window_size:
        input_data = scaled_new_data[-window_size:]
        input_data = input_data.reshape(1, window_size, 1)
        
        # Fazer a previsão
        prediction = loaded_model.predict(input_data)
        prediction = loaded_scaler.inverse_transform(prediction)
        return prediction[0][0]
    else:
        return "Erro: Não há dados suficientes para fazer a previsão"

# Exemplo de uso da função de previsão
# Suponha que estes são novos dados de preços de fechamento
new_prices = [122.8293, 122.8293, 122.6284, 122.8476, 122.8567]
predicted_price = make_prediction(new_prices)
print(f"Preço previsto: {predicted_price}")