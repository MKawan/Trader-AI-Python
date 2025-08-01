import os
import pandas as pd
import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.preprocessing import StandardScaler
import mplfinance as mpf
from datetime import datetime, timedelta

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length])
    return np.array(X)

# Função para prever os dados
def make_predictions(model_path, csv_file_path, seq_length=30, n_predictions=60):
    # Verificar se o arquivo do modelo existe
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"O arquivo do modelo '{model_path}' não foi encontrado. Verifique o caminho.")

    # Carregar o modelo treinado, especificando métricas padrão
    custom_objects = {'mse': tf.keras.losses.MeanSquaredError(), 'mae': tf.keras.metrics.MeanAbsoluteError()}
    model = load_model(model_path, custom_objects=custom_objects)
    print("Modelo carregado com sucesso.")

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

    # Selecionar as colunas necessárias
    data = input_data[['open', 'high', 'low', 'close']].values

    # Normalizar os dados com StandardScaler
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Última sequência de dados para previsão
    last_sequence = scaled_data[-seq_length:]
    current_sequence = last_sequence.copy()
    predictions = []

    # Gerar previsões
    last_datetime = input_data.index[-1]
    for _ in range(n_predictions):
        X_pred = current_sequence.reshape((1, seq_length, 4))  # 4 features: open, high, low, close
        next_pred = model.predict(X_pred, verbose=0)[0]  # Prever todas as 4 colunas
        
        # Adicionar a previsão à lista
        predictions.append(next_pred)
        
        # Atualizar a sequência
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred

    # Desnormalizar as previsões
    predictions = np.array(predictions)
    predictions_denorm = scaler.inverse_transform(predictions)

    # Gerar datetimes para as previsões (intervalos de 1 minuto)
    pred_datetimes = [last_datetime + timedelta(minutes=i+1) for i in range(n_predictions)]

    # Criar DataFrame de previsões
    predictions_df = pd.DataFrame(predictions_denorm, columns=['open', 'high', 'low', 'close'], index=pred_datetimes)
    return predictions_df, input_data

# Função para criar gráficos de velas
def plot_candlestick(predictions_df, real_data, output_prefix):
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Dados reais (últimos 60 minutos)
    real_subset = real_data.tail(60)

    # Gráfico com valores decimais (padrão)
    mpf.plot(predictions_df, type='candle', style='charles', title='Previsão AI (Decimal)',
             savefig=f'{output_prefix}_pred_candle_decimal_{current_time}.png')
    mpf.plot(real_subset, type='candle', style='charles', title='Dados Reais (Decimal)',
             savefig=f'{output_prefix}_real_candle_decimal_{current_time}.png')

    # Gráfico com valores float32
    pred_df_float = predictions_df.astype(np.float32)
    real_subset_float = real_subset.astype(np.float32)
    mpf.plot(pred_df_float, type='candle', style='charles', title='Previsão AI (Float)',
             savefig=f'{output_prefix}_pred_candle_float_{current_time}.png')
    mpf.plot(real_subset_float, type='candle', style='charles', title='Dados Reais (Float)',
             savefig=f'{output_prefix}_real_candle_float_{current_time}.png')

    print(f"Gráficos salvos com prefixo '{output_prefix}' e timestamp {current_time}")

# Exemplo de uso
if __name__ == "__main__":
    model_path = "./model/m5/intraday_model_m5_v2.h5"  # Caminho do modelo treinado
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Dados de entrada

    try:
        # Gerar previsões
        predictions_df, real_data = make_predictions(model_path, csv_file_path, seq_length=944, n_predictions=956)
        print("\nPrevisões para os próximos 40 minutos:")
        print(predictions_df.head(40))

        # Salvar previsões em CSV
        output_file = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        predictions_df.to_csv(output_file)
        print(f"Previsões salvas em '{output_file}'")

        # Gerar gráficos
        plot_candlestick(predictions_df, real_data, output_prefix="./candlestick")

    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráficos: {str(e)}")