import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler  # type: ignore
from keras.models import load_model  # type: ignore

# Carregar o modelo treinado
model_path = "./model/m3/intraday_model_msft_all_v3.h5"
model = load_model(model_path)
print(f"Modelo carregado de {model_path}")

# Definir os caminhos para os arquivos CSV
csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"
csv_real_data_path = "./data/m2/intraday_1min_MSFT_60p.csv"

num_predictions = 60  # Número de previsões futuras

# Carregar os dados de entrada
data = pd.read_csv(csv_file_path)
data.ffill(inplace=True)  # Preenchendo valores ausentes

# Carregar os dados reais para comparação
data_real = pd.read_csv(csv_real_data_path)
data_real.ffill(inplace=True)

# Remover a coluna datetime se existir
if 'datetime' in data.columns:
    data.drop(columns=['datetime'], inplace=True)
if 'datetime' in data_real.columns:
    data_real.drop(columns=['datetime'], inplace=True)

# Selecionar apenas as colunas open, high, low e close
columns_to_keep = ['open', 'high', 'low', 'close']
data = data[columns_to_keep]
data_real = data_real[columns_to_keep]

# Adicionar uma coluna fictícia '% change' para manter a compatibilidade com o modelo treinado
data['% change'] = 0  # Pode ser substituído por valores simulados se necessário
data_real['% change'] = 0  # Garantindo que os dados reais tenham a mesma estrutura

# Normalizar os dados
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)  # Normalizando somente as colunas selecionadas

# Criar sequência de entrada para previsão
def create_input_sequence(data, seq_length):
    return np.array([data[-seq_length:]])

# Definir o tamanho da sequência
tamanho_sequencia = 30

# Criar sequência de entrada
X_input = create_input_sequence(scaled_data, tamanho_sequencia)

# Fazer previsões futuras
future_predictions = []
input_sequence = X_input.copy()
for _ in range(num_predictions):
    prediction = model.predict(input_sequence)
    future_predictions.append(prediction[0])
    new_entry = np.append(input_sequence[0][1:], prediction, axis=0)
    input_sequence = np.array([new_entry])

# Converter previsões de volta ao formato original
future_predictions_inv = scaler.inverse_transform(future_predictions)

# Criar índice de tempo para previsões futuras
future_index = range(len(data), len(data) + num_predictions)

# Gerar gráfico de comparação
plt.figure(figsize=(12, 6))
plt.plot(data_real.index, data_real['open'], label='Dados Reais', color='blue')
plt.plot(future_index, future_predictions_inv[:, 0], label='Previsão', color='red', linestyle='dashed')
plt.xlabel('Tempo')
plt.ylabel('Valor')
plt.title('Comparação entre Previsão e Dados Reais')
plt.legend()

# Salvar a imagem com a data e hora atual
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
image_path = f"./graphics/img/prediction_{timestamp}.png"
plt.savefig(image_path)
print(f"Imagem salva como {image_path}")