import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

# Detectar e inicializar a TPU
try:
    tpu = tf.distribute.cluster_resolver.TPUClusterResolver()  # Detecta a TPU automaticamente (ex.: Colab, Kaggle)
    tf.config.experimental_connect_to_cluster(tpu)
    tf.tpu.experimental.initialize_tpu_system(tpu)
    strategy = tf.distribute.TPUStrategy(tpu)
    print("TPU inicializada com sucesso!")
except ValueError:
    strategy = tf.distribute.get_strategy()  # Usa estratégia padrão (CPU/GPU) se TPU não estiver disponível
    print("Nenhuma TPU encontrada, usando estratégia padrão.")

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length, :4])
    return np.array(X), np.array(y)

# Carregar os dados
df = pd.read_csv('/path/to/your/8years_intraday_1min.csv')

# Selecionar colunas relevantes
data = df[['open', 'high', 'low', 'close', '% change']].values

# Normalizar os dados
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Criar sequências (janela de 120 minutos = 2 horas)
seq_length = 120
X, y = create_sequences(scaled_data, seq_length)

# Dividir os dados (80% treino, 20% teste, sem embaralhar)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Converter dados para tf.data.Dataset (otimizado para TPU)
def create_dataset(X, y, batch_size):
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    dataset = dataset.cache()  # Armazena em cache para acelerar
    dataset = dataset.shuffle(buffer_size=10000)  # Embaralha para melhor generalização
    dataset = dataset.batch(batch_size)  # Define o tamanho do batch
    dataset = dataset.prefetch(tf.data.AUTOTUNE)  # Otimiza o carregamento
    return dataset

batch_size = 64 * strategy.num_replicas_in_sync  # Ajusta o batch size para os 8 núcleos da TPU
train_dataset = create_dataset(X_train, y_train, batch_size)
test_dataset = create_dataset(X_test, y_test, batch_size)

# Definir o modelo dentro do escopo da TPU
with strategy.scope():
    model = keras.Sequential([
        keras.layers.Input(shape=(seq_length, 5)),
        keras.layers.LSTM(256, activation='relu', return_sequences=True),
        keras.layers.Dropout(0.3),
        keras.layers.LSTM(128, activation='relu', return_sequences=True),
        keras.layers.Dropout(0.3),
        keras.layers.LSTM(64, activation='relu', return_sequences=True),
        keras.layers.Dropout(0.3),
        keras.layers.LSTM(32, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(4, activation='linear')  # Saída: open, high, low, close
    ])

    # Compilar o modelo
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss='mse', metrics=['mae'])

# Callbacks
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
checkpoint = keras.callbacks.ModelCheckpoint('/kaggle/working/best_model.keras', monitor='val_loss', save_best_only=True)

# Treinar o modelo
history = model.fit(train_dataset, epochs=100, validation_data=test_dataset, 
                    callbacks=[early_stopping, checkpoint], verbose=1)

# Carregar o melhor modelo salvo
model = keras.models.load_model('/kaggle/working/best_model.keras')

# Fazer previsões
y_pred = model.predict(X_test)  # Previsão direta em NumPy para avaliação

# Desnormalizar as previsões e os valores reais
y_pred_temp = np.hstack((y_pred, np.zeros((y_pred.shape[0], 1))))
y_test_temp = np.hstack((y_test, np.zeros((y_test.shape[0], 1))))
y_pred_desnorm = scaler.inverse_transform(y_pred_temp)[:, :4]
y_test_desnorm = scaler.inverse_transform(y_test_temp)[:, :4]

# Avaliar o modelo para cada métrica
mae_open = mean_absolute_error(y_test_desnorm[:, 0], y_pred_desnorm[:, 0])
mae_high = mean_absolute_error(y_test_desnorm[:, 1], y_pred_desnorm[:, 1])
mae_low = mean_absolute_error(y_test_desnorm[:, 2], y_pred_desnorm[:, 2])
mae_close = mean_absolute_error(y_test_desnorm[:, 3], y_pred_desnorm[:, 3])

print(f"MAE Open: {mae_open:.4f}")
print(f"MAE High: {mae_high:.4f}")
print(f"MAE Low: {mae_low:.4f}")
print(f"MAE Close: {mae_close:.4f}")
print(f"MAE Médio: {(mae_open + mae_high + mae_low + mae_close) / 4:.4f}")

# Visualizar previsões vs. reais (últimos 100 pontos)
fig, axs = plt.subplots(4, 1, figsize=(12, 16))
metrics = ['Open', 'High', 'Low', 'Close']
for i in range(4):
    axs[i].plot(y_test_desnorm[-100:, i], label=f'{metrics[i]} Real')
    axs[i].plot(y_pred_desnorm[-100:, i], label=f'{metrics[i]} Previsto')
    axs[i].legend()
    axs[i].set_title(f'{metrics[i]}: Real vs. Previsto (Últimos 100 minutos)')
plt.tight_layout()
plt.show()

# Testar previsão para 11:07 com os dados reais fornecidos
df_real = pd.read_csv('/path/to/real_data.csv')  # Ajuste o caminho
real_data = df_real[['open', 'high', 'low', 'close', '% change']].values

# Pegar os últimos 120 minutos antes de 11:07 (09:07 a 11:06)
seq_input = real_data[-seq_length-1:-1]
seq_input_scaled = scaler.transform(seq_input)
seq_input_scaled = np.expand_dims(seq_input_scaled, axis=0)

pred_scaled = model.predict(seq_input_scaled)
pred_temp = np.hstack((pred_scaled, np.zeros((pred_scaled.shape[0], 1))))
pred_desnorm = scaler.inverse_transform(pred_temp)[:, :4]

print("\nPrevisão para 2025-03-07 11:07:00:")
print(f"Open: {pred_desnorm[0, 0]:.4f}")
print(f"High: {pred_desnorm[0, 1]:.4f}")
print(f"Low: {pred_desnorm[0, 2]:.4f}")
print(f"Close: {pred_desnorm[0, 3]:.4f}")
print("\nValores reais em 11:07:")
real_11_07 = [389.8200, 390.5550, 389.7100, 390.2762]
print(f"Open: {real_11_07[0]:.4f}, High: {real_11_07[1]:.4f}, Low: {real_11_07[2]:.4f}, Close: {real_11_07[3]:.4f}")

# Salvar o modelo final se o MAE médio for aceitável
mae_avg = (mae_open + mae_high + mae_low + mae_close) / 4
if mae_avg < 1.0:
    model.save('/path/to/intraday_model_lstm_v11.keras', save_format='keras_v3')
    print("Modelo salvo com sucesso!")
else:
    print("MAE médio acima do limite, considere ajustar o modelo.")
