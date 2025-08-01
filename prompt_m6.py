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
    print(f"Dados reais carregados de: {real_csv_path}")
    return real_data

# Função para prever os dados
def make_predictions(model_path, csv_file_path, real_data, seq_length=30, n_predictions=30):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"O arquivo do modelo '{model_path}' não foi encontrado.")

    try:
        model = load_model(model_path, compile=False)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        print("Modelo carregado e recompilado com sucesso.")
    except Exception as e:
        raise ValueError(f"Erro ao carregar o modelo: {str(e)}")

    # Carregar os dados de entrada
    input_data = pd.read_csv(csv_file_path)
    print(f"Dados carregados de: {csv_file_path}")

    required_columns = ['datetime', 'open', 'high', 'low', 'close']
    if not all(col in input_data.columns for col in required_columns):
        raise ValueError("Os dados de entrada devem conter as colunas: 'datetime', 'open', 'high', 'low', 'close'")

    # Converter datetime para o formato datetime do pandas
    input_data['datetime'] = pd.to_datetime(input_data['datetime'])
    input_data.set_index('datetime', inplace=True)

    # Verificar se há dados suficientes
    if len(input_data) < seq_length:
        raise ValueError(f"O arquivo de entrada deve ter pelo menos {seq_length} linhas.")

    # Pegar o último timestamp dos dados de entrada
    last_datetime = input_data.index[-1]
    print(f"Último timestamp dos dados de entrada: {last_datetime}")

    # Selecionar apenas as colunas necessárias (ignorando 'volume')
    data = input_data[['open', 'high', 'low', 'close']].values

    # Normalizar os dados
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Criar sequência inicial (últimos seq_length minutos)
    initial_sequence = scaled_data[-seq_length:]
    current_sequence = initial_sequence.copy()
    predictions = []

    # Gerar previsões
    for i in range(n_predictions):
        X_pred = current_sequence.reshape((1, seq_length, 4))  # 4 colunas: open, high, low, close
        next_pred = model.predict(X_pred, verbose=0)[0]
        predictions.append(next_pred)
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred

    # Desnormalizar as previsões
    predictions = np.array(predictions)
    predictions_denorm = scaler.inverse_transform(predictions)

    # Usar os datetimes do arquivo de comparação para as previsões
    real_data_timestamps = real_data.index
    if len(real_data_timestamps) < n_predictions:
        raise ValueError(f"O arquivo de comparação deve ter pelo menos {n_predictions} linhas para alinhar as previsões.")
    
    # Pegar os primeiros n_predictions timestamps do arquivo de comparação
    pred_datetimes = real_data_timestamps[:n_predictions]
    print(f"Primeiro timestamp previsto: {pred_datetimes[0]}")
    print(f"Último timestamp previsto: {pred_datetimes[-1]}")

    # Criar DataFrame de previsões com os timestamps do arquivo de comparação
    predictions_df = pd.DataFrame(predictions_denorm, columns=['open', 'high', 'low', 'close'], index=pred_datetimes)
    # Formatando para 4 casas decimais
    predictions_df = predictions_df.round(4)
    return predictions_df, input_data

# Função para criar gráficos comparativos
def plot_line_comparison(predictions_df, real_data_comparison, output_prefix):
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    real_subset_comparison = real_data_comparison[['open', 'high', 'low', 'close']].iloc[:len(predictions_df)].round(4)

    # Criar figura com 4 subplots (um para cada métrica)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 20), sharex=True)

    # Open
    ax1.plot(predictions_df.index, predictions_df['open'], label='Open (Previsão)', color='green', linestyle='--')
    ax1.plot(real_subset_comparison.index, real_subset_comparison['open'], label='Open (Real)', color='green')
    ax1.set_title('Comparação Open: Previsão vs Real')
    ax1.legend()

    # High
    ax2.plot(predictions_df.index, predictions_df['high'], label='High (Previsão)', color='blue', linestyle='--')
    ax2.plot(real_subset_comparison.index, real_subset_comparison['high'], label='High (Real)', color='blue')
    ax2.set_title('Comparação High: Previsão vs Real')
    ax2.legend()

    # Low
    ax3.plot(predictions_df.index, predictions_df['low'], label='Low (Previsão)', color='red', linestyle='--')
    ax3.plot(real_subset_comparison.index, real_subset_comparison['low'], label='Low (Real)', color='red')
    ax3.set_title('Comparação Low: Previsão vs Real')
    ax3.legend()

    # Close
    ax4.plot(predictions_df.index, predictions_df['close'], label='Close (Previsão)', color='black', linestyle='--')
    ax4.plot(real_subset_comparison.index, real_subset_comparison['close'], label='Close (Real)', color='black')
    ax4.set_title('Comparação Close: Previsão vs Real')
    ax4.legend()

    plt.suptitle('Comparação: Previsões vs Dados Reais (Decimal .4f)', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f'{output_prefix}_comparison_{current_time}.png')
    plt.close(fig)

    print(f"Gráfico salvo com prefixo '{output_prefix}' e timestamp {current_time}")

# Exemplo de uso
if __name__ == "__main__":
    # Caminhos dos arquivos (substitua pelos reais)
    model_path = "./model/m5/intraday_model_m5_v2.h5"
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Arquivo com os dados de entrada
    real_csv_path = "./data/m2/intraday_1min_MSFT_60p.csv"  # Arquivo com dados reais para comparação

    try:
        real_data_comparison = load_real_data(real_csv_path)
        predictions_df, input_data = make_predictions(
            model_path, 
            csv_file_path, 
            real_data=real_data_comparison,  # Passar os dados reais para alinhar os timestamps
            seq_length=30, 
            n_predictions=30
        )
        print("\nPrevisões para os próximos 30 minutos alinhadas com os timestamps do arquivo de comparação:")
        print(predictions_df)
        predictions_df.to_csv(f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        print("Previsões salvas em arquivo CSV")
        plot_line_comparison(predictions_df, real_data_comparison, output_prefix="./line")
    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráficos: {str(e)}")