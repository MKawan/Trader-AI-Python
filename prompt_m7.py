import os
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length])
    return np.array(X)

# Função para carregar dados reais de um CSV separado
def load_real_data(real_csv_path):
    real_data = pd.read_csv(real_csv_path)
    required_columns = ['datetime', 'open', 'high', 'low', 'close']
    if not all(col in real_data.columns for col in required_columns):
        raise ValueError("Os dados reais devem conter as colunas: 'datetime', 'open', 'high', 'low', 'close'")
    
    real_data['datetime'] = pd.to_datetime(real_data['datetime'])
    real_data.set_index('datetime', inplace=True)
    # Ordenar em ordem decrescente
    real_data = real_data.sort_index(ascending=False)
    print(f"Dados reais carregados de: {real_csv_path}")
    return real_data

# Função para prever os dados
def make_predictions(model_path, csv_file_path, real_data, seq_length=60, n_predictions=100):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"O arquivo do modelo '{model_path}' não foi encontrado.")

    # Carregar o modelo treinado
    try:
        model = load_model(model_path, compile=False)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        print("Modelo carregado e recompilado com sucesso.")
    except Exception as e:
        raise ValueError(f"Erro ao carregar o modelo: {str(e)}")

    # Carregar os dados de entrada
    input_data = pd.read_csv(csv_file_path)
    print(f"Dados carregados de: {csv_file_path}")

    # Verificar as colunas necessárias
    required_columns = ['datetime', 'open', 'high', 'low', 'close']
    if not all(col in input_data.columns for col in required_columns):
        raise ValueError("Os dados de entrada devem conter as colunas: 'datetime', 'open', 'high', 'low', 'close'")

    # Converter datetime para o formato datetime do pandas
    input_data['datetime'] = pd.to_datetime(input_data['datetime'])
    input_data.set_index('datetime', inplace=True)
    # Ordenar em ordem decrescente
    input_data = input_data.sort_index(ascending=False)

    # Selecionar as colunas necessárias
    data = input_data[['open', 'high', 'low', 'close']].values

    # Normalizar os dados
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Criar sequência inicial (últimos seq_length minutos)
    if len(scaled_data) < seq_length:
        raise ValueError(f"O arquivo de entrada deve ter pelo menos {seq_length} linhas.")
    initial_sequence = scaled_data[:seq_length]  # Pegar os primeiros em vez dos últimos
    current_sequence = initial_sequence.copy()
    predictions = []

    # Gerar previsões
    for _ in range(n_predictions):
        X_pred = current_sequence.reshape((1, seq_length, 4))
        next_pred = model.predict(X_pred, verbose=0)[0]
        predictions.append(next_pred)
        current_sequence = np.roll(current_sequence, 1, axis=0)  # Shift para frente
        current_sequence[0] = next_pred  # Adicionar no início

    # Desnormalizar as previsões
    predictions = np.array(predictions)
    predictions_denorm = scaler.inverse_transform(predictions)

    # Usar datetimes do arquivo real para as previsões
    if len(real_data) < n_predictions:
        raise ValueError(f"O arquivo real deve ter pelo menos {n_predictions} linhas para comparação.")
    pred_datetimes = real_data.index[:n_predictions]  # Pegar os primeiros n_predictions datetimes

    # Criar DataFrame de previsões
    predictions_df = pd.DataFrame(predictions_denorm, columns=['open', 'high', 'low', 'close'], index=pred_datetimes)
    return predictions_df, input_data

# Função para criar gráficos de linha
def plot_line_comparison(predictions_df, input_data, real_data_comparison, output_prefix):
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    real_subset_input = input_data.head(len(predictions_df))  # Mudado de tail para head
    real_subset_comparison = real_data_comparison.head(len(predictions_df))  # Mudado de tail para head

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
    # Previsões
    ax1.plot(predictions_df.index, predictions_df['open'], label='Open', color='green')
    ax1.plot(predictions_df.index, predictions_df['high'], label='High', color='blue')
    ax1.plot(predictions_df.index, predictions_df['low'], label='Low', color='red')
    ax1.plot(predictions_df.index, predictions_df['close'], label='Close', color='black')
    ax1.set_title('Previsão AI (Decimal)')
    ax1.legend()
    # Dados reais de entrada
    ax2.plot(real_subset_input.index, real_subset_input['open'], label='Open', color='green')
    ax2.plot(real_subset_input.index, real_subset_input['high'], label='High', color='blue')
    ax2.plot(real_subset_input.index, real_subset_input['low'], label='Low', color='red')
    ax2.plot(real_subset_input.index, real_subset_input['close'], label='Close', color='black')
    ax2.set_title('Dados Reais - Entrada (Decimal)')
    ax2.legend()
    # Dados reais de comparação
    ax3.plot(real_subset_comparison.index, real_subset_comparison['open'], label='Open', color='green')
    ax3.plot(real_subset_comparison.index, real_subset_comparison['high'], label='High', color='blue')
    ax3.plot(real_subset_comparison.index, real_subset_comparison['low'], label='Low', color='red')
    ax3.plot(real_subset_comparison.index, real_subset_comparison['close'], label='Close', color='black')
    ax3.set_title('Dados Reais - Comparação (Decimal)')
    ax3.legend()
    plt.suptitle('Comparação: Previsões vs Dados Reais (Decimal)', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'{output_prefix}_comparison_decimal_{current_time}.png')
    plt.close(fig)

    print(f"Gráficos salvos com prefixo '{output_prefix}' e timestamp {current_time}")

# Exemplo de uso
if __name__ == "__main__":
    model_path = "./model/m6/intraday_model_lstm_m6_v1.h5"
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"
    real_csv_path = "./data/m2/intraday_1min_MSFT_60p.csv"

    try:
        real_data_comparison = load_real_data(real_csv_path)
        predictions_df, input_data = make_predictions(model_path, csv_file_path, real_data_comparison, seq_length=60, n_predictions=60)
        print("\nPrevisões para os próximos 100 minutos:")
        print(predictions_df.head(100))
        # Salva o CSV com o nome "datetime" na primeira coluna
        predictions_df.to_csv(f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", index_label='datetime')
        print("Previsões salvas em arquivo CSV com coluna 'datetime'")
        plot_line_comparison(predictions_df, input_data, real_data_comparison, output_prefix="./line")
    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráficos: {str(e)}")