import pandas as pd
import numpy as np
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import tensorflow as tf

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length, :])
    return np.array(X)

# Função para preparar os dados e fazer previsões
def make_predictions(model_path, csv_file_path, seq_length=30, n_predictions=60):
    # Carregar o modelo salvo com métricas/loss personalizadas
    model = load_model(model_path, custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
    print("Modelo carregado com sucesso.")

    # Carregar os dados do CSV
    try:
        input_data = pd.read_csv(csv_file_path)
        print(f"Dados carregados de: {csv_file_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo CSV não encontrado em: {csv_file_path}")

    # Verificar apenas as colunas mínimas necessárias
    required_columns = ['open', 'high', 'low', 'close']
    if not all(col in input_data.columns for col in required_columns):
        raise ValueError("Os dados de entrada devem conter as colunas: 'open', 'high', 'low', 'close'")

    # Calcular '% change' a partir de 'close'
    input_data['% change'] = input_data['close'].pct_change().fillna(0)
    
    # Selecionar as colunas necessárias (agora incluindo '% change')
    final_columns = ['open', 'high', 'low', 'close', '% change']
    data = input_data[final_columns].values

    # Normalizar os dados
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # Verificar se há dados suficientes para criar pelo menos uma sequência
    if len(scaled_data) < seq_length:
        raise ValueError(f"Os dados de entrada devem ter pelo menos {seq_length} linhas para criar uma sequência.")

    # Criar a sequência inicial
    initial_sequence = scaled_data[-seq_length:, :]
    current_sequence = initial_sequence.copy()

    # Lista para armazenar as previsões
    predictions = []

    # Fazer as previsões para todas as colunas
    for _ in range(n_predictions):
        # Preparar a sequência para previsão (adicionar dimensão de batch)
        X = current_sequence.reshape((1, seq_length, current_sequence.shape[1]))
        
        # Fazer a previsão
        next_pred = model.predict(X, verbose=0)[0]
        
        # Desnormalizar as previsões
        next_pred_denorm = scaler.inverse_transform([next_pred])[0]
        
        # Adicionar a previsão à lista
        predictions.append(next_pred_denorm)
        
        # Atualizar a sequência para a próxima previsão
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred  # Atualiza com a previsão normalizada

    # Converter previsões para DataFrame
    predictions_df = pd.DataFrame(predictions, columns=final_columns)
    return predictions_df

# Função para criar e salvar o gráfico
def plot_comparison(predictions, real_data_path, output_file="comparison_plot.png"):
    # Carregar os dados reais
    try:
        real_data = pd.read_csv(real_data_path)
        print(f"Dados reais carregados de: {real_data_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo CSV de dados reais não encontrado em: {real_data_path}")

    # Verificar se 'open' está nos dados reais
    if 'open' not in real_data.columns:
        raise ValueError("Os dados reais devem conter a coluna 'open'")

    # Pegar os valores previstos e reais para 'open'
    predicted_open = predictions['open'].values
    real_open = real_data['open'].head(60).values  # Pegar os 60 primeiros valores reais

    # Criar índices para o gráfico (incrementar 1 minuto para cada previsão)
    pred_indices = np.arange(0, len(predicted_open))  # Índices de 0 a 59 para previsões
    real_indices = np.arange(0, len(real_open))  # Índices de 0 a 59 para dados reais
    pred_time = np.arange(1, len(predicted_open) + 1)  # Representa os minutos (1, 2, ..., 60)
    real_time = np.arange(1, len(real_open) + 1)  # Representa os minutos (1, 2, ..., 60)

    # Criar o gráfico
    plt.figure(figsize=(12, 6))
    plt.plot(pred_time, predicted_open, label='Previsões da IA (Open)', color='green', marker='x')
    plt.plot(real_time, real_open, label='Dados Reais (Open)', color='red', marker='s')
    
    plt.xlabel('Tempo (minutos)')
    plt.ylabel('Preço de Abertura (Open)')
    plt.title('Comparação: Previsões da IA vs Dados Reais')
    plt.legend()
    plt.grid(True)
    
    # Salvar o gráfico no formato especificado
    plt.savefig(output_file)
    print(f"Gráfico salvo como '{output_file}'")
    # plt.show()  # Comentado para evitar exibição em ambiente não interativo

# Exemplo de uso
if __name__ == "__main__":
    # Caminho do modelo salvo
    model_path = "./model/m3/intraday_model_msft_all_v3.h5"  # Ajuste para o caminho correto
    
    # Caminho do arquivo CSV com os dados de entrada
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Caminho dos dados de entrada
    
    # Caminho do arquivo CSV com os dados reais (60 períodos futuros)
    real_data_path = "./data/m2/intraday_1min_MSFT_60p.csv"  # Ajuste para o caminho dos dados reais

    # Formato da imagem de saída (pode ser .png, .jpg, .svg, .pdf, etc.)
    output_image = "./graphics/img/comparison_plot_3.png"  # Altere a extensão para mudar o formato

    try:
        # Fazer as previsões
        predictions = make_predictions(model_path, csv_file_path, seq_length=30, n_predictions=40)
        print("\nPrevisões para os próximos 60 períodos:")
        print(predictions.head(40))  # Mostrar todas as 60 previsões
        
        # Salvar as previsões em um CSV
        predictions.to_csv("predictions.csv", index=False)
        print("Previsões salvas em 'predictions.csv'")

        # Criar e salvar o gráfico de comparação
        plot_comparison(predictions, real_data_path, output_file=output_image)

    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráfico: {str(e)}")
