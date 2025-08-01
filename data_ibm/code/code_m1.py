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
df = pd.read_csv('/kaggle/input/data-imb/arquivo_imb_2023-01_2024-03.csv')  # Ajustado para seu arquivo combinado

# Verificar dados brutos
print("Verificando dados brutos...")
print("NaN presentes:", df[['open', 'high', 'low', 'close', 'volume']].isna().sum())
data = df[['open', 'high', 'low', 'close', 'volume']].values  # 5 colunas

# Verificar valores extremos e ajustar
print("Máximos:", data.max(axis=0))
print("Mínimos:", data.min(axis=0))
if np.any(np.isinf(data)) or np.any(data <= 0):
    print("Valores inválidos encontrados (inf ou <= 0), ajustando...")
    data = np.where(np.isinf(data) | (data <= 0), np.nan, data)
    data = data[~np.isnan(data).any(axis=1)]
    print("Dados ajustados - novos mínimos:", data.min(axis=0))

# Normalizar os dados
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Salvar o scaler
with open('/kaggle/working/scaler_v11_ibm_p60.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler salvo em 'scaler_v15_ibm_p60.pkl'")

# Verificar escalonamento
if np.any(np.isnan(scaled_data)) or np.any(np.isinf(scaled_data)):
    print("Problema no escalonamento, substituindo NaN/Inf por 0...")
    scaled_data = np.nan_to_num(scaled_data, nan=0.0, posinf=0.0, neginf=0.0)

# Criar sequências
seq_length = 60
X, y = create_sequences(scaled_data, seq_length)

# Dividir os dados
train_size = int(len(X) * 0.8)
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]

# Criar o modelo ajustado
model = keras.Sequential([
    # keras.layers.Input(shape=(seq_length, 5)),  # Ajustado para 5 colunas
    # keras.layers.LSTM(512, activation='tanh', return_sequences=True),
    # keras.layers.Dropout(0.2),
    # keras.layers.LSTM(256, activation='tanh', return_sequences=True),
    # keras.layers.Dropout(0.2),
    keras.layers.LSTM(128, activation='tanh', return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(64, activation='tanh', return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(32, activation='tanh'),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(5)  # Saída com 5 colunas correspondentes
])

# Compilar com taxa de aprendizado maior e perda Huber
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
              loss='huber',
              metrics=['mae'])

# Callbacks
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_mae', 
    patience=20, 
    mode='min', 
    restore_best_weights=True
)

checkpoint = keras.callbacks.ModelCheckpoint(
    '/kaggle/working/best_model_v11_imb_p60.keras', 
    monitor='val_mae', 
    mode='min', 
    save_best_only=True
)

custom_stop = CustomMAEStop(threshold=0.15)

# Treinar o modelo
history = model.fit(
    X_train, 
    y_train, 
    epochs=150, 
    batch_size=32, 
    validation_data=(X_val, y_val), 
    callbacks=[early_stopping, checkpoint, custom_stop],
    verbose=1
)

# Verificar e exibir MAE final
final_val_mae = min(history.history['val_mae'])  # Corrigido 'valumae' para 'val_mae'
mae_threshold = 0.05

print(f"Menor MAE de validação: {final_val_mae:.4f}")
if final_val_mae <= mae_threshold:
    model.save('/kaggle/working/intraday_model_v11_p60.keras')
    print(f"Modelo salvo com sucesso em 'intraday_model_v15.keras' (MAE de validação: {final_val_mae:.4f})")
else:
    print(f"Precisão insuficiente (MAE de validação: {final_val_mae:.4f}), ajuste o modelo.")

# Gerar previsões de exemplo
example_pred = model.predict(X_val[:100], verbose=0)
example_pred_unscaled = scaler.inverse_transform(example_pred)
example_real_unscaled = scaler.inverse_transform(y_val[:100])

# Exibir previsões
print("\nExemplo de previsões (desnormalizadas):")
print(pd.DataFrame(example_pred_unscaled, columns=['open', 'high', 'low', 'close', 'volume']).head())

# Visualizar previsões vs valores reais (coluna 'close')
plt.figure(figsize=(10, 6))
plt.plot(example_real_unscaled[:, 3], label='Real Close', color='blue')
plt.plot(example_pred_unscaled[:, 3], label='Predicted Close', color='orange')
plt.title('Previsões vs Valores Reais (Close)')
plt.xlabel('Timestep')
plt.ylabel('Preço')
plt.legend()
plt.show()