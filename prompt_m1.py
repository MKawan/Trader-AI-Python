import pandas as pd
import numpy as np
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length, :])
    return np.array(X)

# Função para preparar os dados e fazer previsões
def make_predictions(model_path, csv_file_path, seq_length=30, n_predictions=60):
    # Carregar o modelo salvo
    model = load_model(model_path)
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

    # Fazer 60 previsões
    for _ in range(n_predictions):
        # Preparar a sequência para previsão (adicionar dimensão de batch)
        X = current_sequence.reshape((1, seq_length, current_sequence.shape[1]))
        
        # Fazer a previsão
        next_pred = model.predict(X, verbose=0)[0][0]
        
        # Criar um novo vetor de previsão com zeros para as outras colunas
        next_pred_vector = np.zeros((1, data.shape[1]))
        next_pred_vector[0, 0] = next_pred  # Previsão para 'open'
        
        # Desnormalizar a previsão
        next_pred_denorm = scaler.inverse_transform(next_pred_vector)[0]
        
        # Adicionar a previsão à lista
        predictions.append(next_pred_denorm)
        
        # Atualizar a sequência para a próxima previsão
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred_vector[0]  # Atualiza com a previsão normalizada

    # Converter previsões para DataFrame
    predictions_df = pd.DataFrame(predictions, columns=final_columns)
    return predictions_df

# Exemplo de uso
if __name__ == "__main__":
    # Caminho do modelo salvo
    model_path = "./model/m3/intraday_model_msft_all_v3.h5"  # Ajuste para o caminho correto
    
    # Caminho do arquivo CSV com os dados de entrada
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Caminho conforme seu output

    try:
        # Fazer as previsões
        predictions = make_predictions(model_path, csv_file_path, seq_length=30, n_predictions=60)
        print("\nPrevisões para os próximos 60 períodos:")
        print(predictions.head(60))  # Mostrar todas as 60 previsões
        
        # Opcional: Salvar as previsões em um CSV
        predictions.to_csv("predictions.csv", index=False)
        print("Previsões salvas em 'predictions.csv'")

    except Exception as e:
        print(f"Erro ao fazer previsões: {str(e)}")