import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler  # type: ignore
from keras.models import Sequential  # type: ignore
from keras.layers import LSTM, Dense, Dropout  # type: ignore
from keras.callbacks import ModelCheckpoint, EarlyStopping  # type: ignore
import matplotlib.pyplot as plt

# Configuração para GPU (não se preocupe com o hardware, já que você está usando a H100)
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
        y.append(data[i, -1])  # Vamos prever a última coluna (geralmente o preço de fechamento)
    return np.array(X), np.array(y)

# Configurar o modelo
def build_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)  # Saída com previsão de preço de fechamento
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
    
    # Remover a coluna datetime
    data.drop(columns=['datetime'], inplace=True)
    
    # Preencher valores ausentes
    data.ffill(inplace=True)
    
    # Selecionar todas as colunas numéricas (exceto datetime)
    numeric_data = data.select_dtypes(include=[np.number])
    
    # Normalizar os dados
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(numeric_data)  # Normalizando todas as colunas numéricas
    
    # Criar sequências
    X, y = create_sequences(scaled_data, tamanho_sequencia)
    
    # Verificar a forma de X e y
    print(f"Forma de X: {X.shape}, Forma de y: {y.shape}")
    
    # Dividir em treino e teste (80% treino, 20% teste)
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Verificar as formas de X_train e X_test
    print(f"Forma de X_train: {X_train.shape}, Forma de X_test: {X_test.shape}")
    
    # Construir o modelo
    model = build_model((X_train.shape[1], X_train.shape[2]))
    
    # Callbacks para melhorar o treinamento
    checkpoint = ModelCheckpoint("best_model.h5", monitor="val_loss", save_best_only=True, mode="min", verbose=1)
    early_stopping = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1)
    
    # Treinamento do modelo
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=50,  # Aumente o número de épocas
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stopping]
    )
    
    # Avaliar o modelo no conjunto de teste
    loss = model.evaluate(X_test, y_test)
    print(f"Loss no conjunto de teste: {loss}")

    # Salvar o modelo final
    model.save("/kaggle/working/intraday_model_m4_final.h5")
    print("Modelo final salvo como 'intraday_model_m4_final.h5'")

# Plotando o progresso do treinamento (loss)
plt.plot(history.history['loss'], label='Loss (treinamento)')
plt.plot(history.history['val_loss'], label='Loss (validação)')
plt.title('Progresso do Treinamento')
plt.xlabel('Épocas')
plt.ylabel('Loss')
plt.legend()
plt.show()
