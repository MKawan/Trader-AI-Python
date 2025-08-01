import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
import pickle
import matplotlib.pyplot as plt

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)

# Callback personalizado para parar quando val_mae <= 0.15
class CustomMAEStop(keras.callbacks.Callback):
    def __init__(self, threshold):
        super(CustomMAEStop, self).__init__()
        self.threshold = threshold

    def on_epoch_end(self, epoch, logs=None):
        val_mae = logs.get('val_mae')
        if val_mae <= self.threshold:
            print(f"\nMAE de validação ({val_mae:.4f}) atingiu o limiar de {self.threshold:.4f}. Parando o treinamento.")
            self.model.stop_training = True

# Carregar os dados
df = pd.read_csv('arquivo_combinado.csv')

# Verificar dados brutos
print("Verificando dados brutos...")
print("NaN presentes:", df[['open', 'high', 'low', 'close', 'volume']].isna().sum())

# Separar preços e volume
prices = df[['open', 'high', 'low', 'close']].values
volume = df['volume'].values.reshape(-1, 1)

# Aplicar transformação logarítmica ao volume
volume_log = np.log1p(volume)  # log(1 + x) para lidar com zeros

# Normalizar preços e volume separadamente
scaler_prices = StandardScaler()
scaler_volume = StandardScaler()
prices_scaled = scaler_prices.fit_transform(prices)
volume_scaled = scaler_volume.fit_transform(volume_log)
data_scaled = np.hstack((prices_scaled, volume_scaled))  # Combinar novamente

# Salvar os scalers
with open('scaler_prices_v16.pkl', 'wb') as f:
    pickle.dump(scaler_prices, f)
with open('scaler_volume_v16.pkl', 'wb') as f:
    pickle.dump(scaler_volume, f)
print("Scalers salvos em 'scaler_prices_v16.pkl' e 'scaler_volume_v16.pkl'")

# Criar sequências
seq_length = 60
X, y = create_sequences(data_scaled, seq_length)
y_prices = y[:, :4]  # open, high, low, close
y_volume = y[:, 4:]  # volume

# Dividir os dados
train_size = int(len(X) * 0.8)
X_train, X_val = X[:train_size], X[train_size:]
y_train_prices, y_val_prices = y_prices[:train_size], y_prices[train_size:]
y_train_volume, y_val_volume = y_volume[:train_size], y_volume[train_size:]

# Criar o modelo com saídas separadas
inputs = keras.layers.Input(shape=(seq_length, 5))
x = keras.layers.LSTM(512, activation='tanh', return_sequences=True)(inputs)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.LSTM(256, activation='tanh', return_sequences=True)(x)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.LSTM(128, activation='tanh', return_sequences=True)(x)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.LSTM(64, activation='tanh', return_sequences=True)(x)
x = keras.layers.Dropout(0.2)(x)
x = keras.layers.LSTM(32, activation='tanh')(x)

# Saída para preços
prices_output = keras.layers.Dense(16, activation='relu')(x)
prices_output = keras.layers.Dense(4, name='prices')(prices_output)  # open, high, low, close

# Saída para volume
volume_output = keras.layers.Dense(16, activation='relu')(x)
volume_output = keras.layers.Dense(1, name='volume')(volume_output)  # volume

model = keras.Model(inputs=inputs, outputs=[prices_output, volume_output])

# Compilar com perdas separadas
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
              loss={'prices': 'huber', 'volume': 'mae'},
              loss_weights={'prices': 1.0, 'volume': 0.5},  # Ajustar peso do volume
              metrics={'prices': 'mae', 'volume': 'mae'})

# Callbacks
early_stopping = keras.callbacks.EarlyStopping(monitor='val_prices_mae', patience=20, mode='min', restore_best_weights=True)
checkpoint = keras.callbacks.ModelCheckpoint('best_model_v16.keras', monitor='val_prices_mae', mode='min', save_best_only=True)
custom_stop = CustomMAEStop(threshold=0.15)

# Treinar o modelo
history = model.fit(
    X_train, 
    {'prices': y_train_prices, 'volume': y_train_volume},
    epochs=150,
    batch_size=32,
    validation_data=(X_val, {'prices': y_val_prices, 'volume': y_val_volume}),
    callbacks=[early_stopping, checkpoint, custom_stop],
    verbose=1
)

# Verificar MAE final
final_val_mae_prices = min(history.history['val_prices_mae'])
print(f"Menor MAE de validação (preços): {final_val_mae_prices:.4f}")
if final_val_mae_prices <= 0.15:
    model.save('intraday_model_v16.keras')
    print(f"Modelo salvo em 'intraday_model_v16.keras' (MAE de validação: {final_val_mae_prices:.4f})")

# Gerar previsões de exemplo
pred_prices_scaled, pred_volume_scaled = model.predict(X_val[:100], verbose=0)
pred_prices = scaler_prices.inverse_transform(pred_prices_scaled)
pred_volume = np.expm1(scaler_volume.inverse_transform(pred_volume_scaled))  # Inverter log1p
pred_unscaled = np.hstack((pred_prices, pred_volume))

real_prices = scaler_prices.inverse_transform(y_val_prices[:100])
real_volume = np.expm1(scaler_volume.inverse_transform(y_val_volume[:100]))
real_unscaled = np.hstack((real_prices, real_volume))

# Exibir previsões
print("\nExemplo de previsões (desnormalizadas):")
print(pd.DataFrame(pred_unscaled, columns=['open', 'high', 'low', 'close', 'volume']).head())

# Visualizar volume previsto vs real
plt.figure(figsize=(10, 6))
plt.plot(real_unscaled[:, 4], label='Real Volume', color='blue')
plt.plot(pred_unscaled[:, 4], label='Predicted Volume', color='orange')
plt.title('Previsões vs Valores Reais (Volume)')
plt.xlabel('Timestep')
plt.ylabel('Volume')
plt.legend()
plt.show()