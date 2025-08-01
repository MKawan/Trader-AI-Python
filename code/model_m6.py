import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Carregar os dados do CSV (substitua 'dados.csv' pelo seu arquivo)
df = pd.read_csv('/kaggle/input/msft-price-dataset-all-timeframe/MSFT_1min.csv')

# Remover colunas desnecessárias
df = df.drop(columns=['datetime', '% change'])

# Separar entrada (X) e saída (y)
X = df.values  # Entradas são todas as colunas
y = df.values  # Saída também são todas as colunas (prevendo todas)

# Normalizar os dados usando StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)
y = scaler.transform(y)

# Dividir os dados em treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar o modelo de rede neural com mais camadas
model = keras.Sequential([
    keras.layers.Dense(256, activation='relu', input_shape=(X.shape[1],)),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(y.shape[1], activation='linear')  # Saída com todas as colunas
])

# Compilar o modelo
model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss='mse', metrics=['mae'])

# Treinar o modelo com early stopping
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), callbacks=[early_stopping], verbose=1)

# Avaliar o modelo
loss, mae = model.evaluate(X_test, y_test)
accuracy = 1 - mae  # Aproximação para precisão

print(f'Erro médio absoluto: {mae:.4f}')
print(f'Precisão aproximada: {accuracy:.4%}')

# Garantir que o modelo tenha pelo menos 85% de precisão antes de salvar
if accuracy >= 0.85:
    model.save('/kaggle/working/intraday_model_m5_v2.h5')
    print("Modelo salvo com sucesso!")
else:
    print("Precisão insuficiente, ajuste o modelo e treine novamente.")

