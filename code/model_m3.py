import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler  # type: ignore
from keras.models import Sequential  # type: ignore
from keras.layers import LSTM, Dense, Dropout  # type: ignore

# Configuração para GPU
print("Configuração de dispositivos disponíveis:")
devices = tf.config.list_physical_devices('GPU')
if devices:
    for device in devices:
        print(f"Dispositivo detectado: {device}")
        tf.config.experimental.set_memory_growth(device, True)
    strategy = tf.distribute.MirroredStrategy()  # Estratégia para múltiplas GPUs, se disponível
    print("Estratégia configurada para GPU(s).")
else:
    strategy = tf.distribute.get_strategy()  # Fallback para CPU
    print("Nenhuma GPU detectada, usando CPU.")

# Definir o caminho para o arquivo CSV específico
csv_file_path = "/kaggle/input/msft-price-dataset-all-timeframe/MSFT_1min.csv"

# Função para criar janelas de sequência
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, :])
        y.append(data[i, :])  # Agora prevemos todas as colunas
    return np.array(X), np.array(y)

# Configurar o modelo
def build_model(input_shape, output_dim):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(50, activation='relu'),
        Dense(output_dim)  # Agora a saída terá o mesmo número de colunas da entrada
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# Definir o tamanho da sequência
tamanho_sequencia = 30

# Estratégia para treinamento com GPU
with strategy.scope():
    print(f"Carregando arquivo: {csv_file_path}")
    
    # Carregar os dados
data = pd.read_csv(csv_file_path)
data.ffill(inplace=True)  # Preenchendo valores ausentes
    
    # Remover a coluna datetime se existir
if 'datetime' in data.columns:
    data.drop(columns=['datetime'], inplace=True)
    
    # Selecionar apenas as colunas numéricas para normalização
numeric_data = data.select_dtypes(include=[np.number])
    
    # Normalizar os dados
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(numeric_data)  # Normalizando somente as colunas numéricas
    
    # Criar sequências
X, y = create_sequences(scaled_data, tamanho_sequencia)
    
    # Verificar a forma de X e y
print(f"Forma de X: {X.shape}, Forma de y: {y.shape}")
    
    # Dividir em treino e teste
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
    
    # Verificar se as formas de X_train e X_test estão corretas
print(f"Forma de X_train: {X_train.shape}, Forma de X_test: {X_test.shape}")
    
    # Construir o modelo
output_dim = y_train.shape[1]  # O número de colunas a serem previstas
model = build_model((X_train.shape[1], X_train.shape[2]), output_dim)
    
    # Treinar o modelo
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=5,  # Treine com poucas épocas inicialmente
    validation_data=(X_test, y_test)
)
    
    # Avaliar o modelo no conjunto de teste
loss = model.evaluate(X_test, y_test)
print(f"Loss: {loss}")

# Salvar o modelo final
model.save("/kaggle/working/intraday_model_msft_all_columns.h5")
print("Modelo salvo como 'intraday_model_msft_all_columns.h5'")
