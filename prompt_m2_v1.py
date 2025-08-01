import pandas as pd
import numpy as np
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from datetime import datetime

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length, :])
    return np.array(X)

# Função para fazer previsões e gerar gráfico
def make_predictions(model_path, input_csv_path, real_csv_path, seq_length=30, n_predictions=60):
    # Carregar o modelo salvo
    model = load_model(model_path)
    print("Modelo carregado com sucesso.")

    # Carregar os dados de entrada
    try:
        input_data = pd.read_csv(input_csv_path)
        print(f"Dados de entrada carregados de: {input_csv_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo CSV não encontrado em: {input_csv_path}")

    # Verificar colunas necessárias
    feature_columns = ['open', 'high', 'low', 'close']
    if not all(col in input_data.columns for col in feature_columns):
        raise ValueError("Os dados de entrada devem conter as colunas: 'open', 'high', 'low', 'close'")

    # Selecionar apenas as colunas numéricas para previsão
    data = input_data[feature_columns].values

    # Normalizar os dados
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # Verificar se há dados suficientes
    if len(scaled_data) < seq_length:
        raise ValueError(f"Os dados de entrada devem ter pelo menos {seq_length} linhas.")

    # Criar sequência inicial
    initial_sequence = scaled_data[-seq_length:, :]
    current_sequence = initial_sequence.copy()

    # Lista para armazenar previsões
    predictions = []

    # Fazer previsões
    for _ in range(n_predictions):
        X = current_sequence.reshape((1, seq_length, current_sequence.shape[1]))
        next_pred = model.predict(X, verbose=0)[0]  # Previsão para todas as features
        next_pred_denorm = scaler.inverse_transform([next_pred])[0]  # Desnormalizar
        predictions.append(next_pred_denorm)
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred  # Atualizar sequência

    # Converter previsões para DataFrame
    predictions_df = pd.DataFrame(predictions, columns=feature_columns)

    # Carregar dados reais para comparação
    try:
        real_data = pd.read_csv(real_csv_path)
        print(f"Dados reais carregados de: {real_csv_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo CSV de dados reais não encontrado em: {real_csv_path}")

    # Garantir que os dados reais tenham as mesmas colunas e pegar apenas os primeiros n_predictions
    real_data = real_data[feature_columns].iloc[:n_predictions]

    # Gerar gráfico comparativo
    plt.figure(figsize=(15, 10))
    
    # Plotar cada coluna
    for i, column in enumerate(feature_columns):
        plt.subplot(len(feature_columns), 1, i+1)
        plt.plot(predictions_df[column], label=f'Previsão - {column}', color='blue', alpha=0.7)
        plt.plot(real_data[column], label=f'Real - {column}', color='orange', alpha=0.7)
        plt.title(f'Comparação: {column}')
        plt.xlabel('Período')
        plt.ylabel(column)
        plt.legend()
        plt.grid(True)

    plt.tight_layout()

    # Gerar nome do arquivo com data e hora atual
    current_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    image_name = f"comparacao_previsoes_{current_time}.png"
    
    # Salvar o gráfico como PNG
    plt.savefig(image_name, bbox_inches='tight')
    print(f"Gráfico salvo como '{image_name}'")
    
    # Opcional: Salvar previsões em CSV
    predictions_df.to_csv("predictions.csv", index=False)
    print("Previsões salvas em 'predictions.csv'")

    return predictions_df

# Exemplo de uso
if __name__ == "__main__":
    model_path = "./model/m1/intraday_model_msft_v1.h5"  # Caminho do modelo treinado
    input_csv_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Dados de entrada para previsão
    real_csv_path = "./data/m2/intraday_1min_MSFT_60p.csv"  # Dados reais para comparação

    try:
        predictions = make_predictions(model_path, input_csv_path, real_csv_path, seq_length=30, n_predictions=60)
        print("\nPrevisões para os próximos 60 períodos:")
        print(predictions.head(60))
    except Exception as e:
        print(f"Erro ao fazer previsões: {str(e)}")