import os
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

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
def make_predictions(model_path, csv_file_path, n_predictions=40):
    # Verificar se o arquivo do modelo existe
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"O arquivo do modelo '{model_path}' não foi encontrado.")

    # Carregar o modelo treinado com métricas padrão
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

    # Selecionar as colunas necessárias (4 features: open, high, low, close)
    data = input_data[['open', 'high', 'low', 'close']].values

    # Normalizar os dados com StandardScaler
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Usar a última amostra como ponto de partida
    last_sample = scaled_data[-1]  # Última linha com 4 features
    current_input = last_sample.copy()
    predictions = []

    # Gerar previsões
    last_datetime = input_data.index[-1]
    for _ in range(n_predictions):
        X_pred = current_input.reshape((1, 4))  # Formato esperado: (1, 4)
        next_pred = model.predict(X_pred, verbose=0)[0]  # Prever todas as 4 colunas
        
        # Adicionar previsão à lista
        predictions.append(next_pred)
        
        # Usar a previsão como próxima entrada
        current_input = next_pred

    # Desnormalizar as previsões
    predictions = np.array(predictions)
    predictions_denorm = scaler.inverse_transform(predictions)

    # Gerar datetimes para as previsões (intervalos de 1 minuto)
    pred_datetimes = [last_datetime + timedelta(minutes=i+1) for i in range(n_predictions)]

    # Criar DataFrame de previsões
    predictions_df = pd.DataFrame(predictions_denorm, columns=['open', 'high', 'low', 'close'], index=pred_datetimes)
    return predictions_df, input_data

# Função para criar gráficos de linha com três subgráficos por imagem
def plot_line_comparison(predictions_df, input_data, real_data_comparison, output_prefix):
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Dados reais do arquivo de entrada (últimos 40 minutos para alinhar com previsões)
    real_subset_input = input_data.tail(len(predictions_df))
    # Dados reais do arquivo de comparação (últimos 40 minutos ou o disponível)
    real_subset_comparison = real_data_comparison.tail(len(predictions_df))

    # Gráfico com valores decimais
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

    print(f"Gráficos de comparação salvos com prefixo '{output_prefix}' e timestamp {current_time}")

# Exemplo de uso
if __name__ == "__main__":
    model_path = "./model/m5/intraday_model_m5_v1.h5"  # Caminho do modelo treinado
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Dados de entrada
    real_csv_path = "./data/m2/intraday_1min_MSFT_60p.csv"  # Dados reais para comparação

    try:
        # Carregar dados reais de comparação
        real_data_comparison = load_real_data(real_csv_path)

        # Gerar previsões
        predictions_df, input_data = make_predictions(model_path, csv_file_path, n_predictions=40)
        print("\nPrevisões para os próximos 40 minutos:")
        print(predictions_df.head(40))

        # Salvar previsões em CSV
        predictions_df.to_csv(f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        print("Previsões salvas em arquivo CSV")

        # Gerar gráficos de comparação
        plot_line_comparison(predictions_df, input_data, real_data_comparison, output_prefix="./line")

    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráficos: {str(e)}")