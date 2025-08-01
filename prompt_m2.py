import pandas as pd
import numpy as np
from keras.models import load_model
import joblib
import matplotlib.pyplot as plt

# Função para criar sequências de dados
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i:i + seq_length, :])
    return np.array(X)

# Função para preparar os dados e fazer previsões
def make_predictions(model_path, scaler_path, csv_file_path, seq_length=30, n_predictions=60):
    # Carregar o modelo salvo
    model = load_model(model_path)
    print("Modelo carregado com sucesso.")
    
    # Carregar o scaler salvo
    scaler = joblib.load(scaler_path)
    print("Scaler carregado com sucesso.")

    # Carregar os dados do CSV para alimentar a IA
    try:
        input_data = pd.read_csv(csv_file_path)
        print(f"Dados de entrada carregados de: {csv_file_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo CSV não encontrado em: {csv_file_path}")

    # Verificar as colunas mínimas necessárias
    required_columns = ['open', 'high', 'low', 'close']
    if not all(col in input_data.columns for col in required_columns):
        raise ValueError("Os dados de entrada devem conter as colunas: 'open', 'high', 'low', 'close'")

    # Ignorar a coluna 'volume', se presente
    if 'volume' in input_data.columns:
        input_data = input_data.drop(columns=['volume'])

    # Calcular '% change' a partir de 'close' para compatibilidade com o modelo
    input_data['% change'] = input_data['close'].pct_change().fillna(0)
    
    # Selecionar as colunas esperadas pelo modelo
    final_columns = ['open', 'high', 'low', 'close', '% change']
    data = input_data[final_columns].values

    # Normalizar os dados com o scaler carregado
    scaled_data = scaler.transform(data)

    # Verificar se há dados suficientes para criar uma sequência
    if len(scaled_data) < seq_length:
        raise ValueError(f"Os dados de entrada devem ter pelo menos {seq_length} linhas para criar uma sequência.")

    # Criar a sequência inicial
    initial_sequence = scaled_data[-seq_length:, :]
    current_sequence = initial_sequence.copy()

    # Lista para armazenar as previsões
    predictions = []

    # Fazer 60 previsões
    for _ in range(n_predictions):
        X = current_sequence.reshape((1, seq_length, current_sequence.shape[1]))
        next_pred_scaled = model.predict(X, verbose=0)[0]  # Prever todas as 5 colunas
        next_pred_denorm = scaler.inverse_transform([next_pred_scaled])[0]
        predictions.append(next_pred_denorm)
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = next_pred_scaled  # Atualizar com todas as colunas previstas

    # Converter previsões para DataFrame
    predictions_df = pd.DataFrame(predictions, columns=final_columns)
    return predictions_df

# Função para criar e salvar o gráfico de comparação
def plot_comparison(predictions, real_data_path):
    # Carregar os dados reais de um arquivo CSV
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
    real_open = real_data['open'].values

    # Criar índices para o gráfico
    pred_indices = np.arange(0, len(predicted_open))
    real_indices = np.arange(0, len(real_open))

    # Criar o gráfico com dois subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Gráfico das previsões
    ax1.plot(pred_indices, predicted_open, label='Previsões da IA (Open)', color='green', marker='x')
    ax1.set_title('Previsões da IA')
    ax1.set_ylabel('Preço de Abertura (Open)')
    ax1.legend()
    ax1.grid(True)

    # Gráfico dos dados reais
    ax2.plot(real_indices, real_open, label='Dados Reais (Open)', color='red', marker='s')
    ax2.set_title('Dados Reais')
    ax2.set_xlabel('Período (minutos)')
    ax2.set_ylabel('Preço de Abertura (Open)')
    ax2.legend()
    ax2.grid(True)

    # Ajustar layout e salvar
    plt.tight_layout()
    plt.savefig('comparacao_previsoes.png')
    print("Gráfico salvo como 'comparacao_previsoes.png'")
    plt.show()

# Exemplo de uso
if __name__ == "__main__":
    # Caminhos dos arquivos
    model_path = "./model/m2/intraday_model_msft_all_v2.h5"  # Modelo treinado
    scaler_path = "./model/m2/scaler_all_v2.pkl"  # Scaler salvo
    csv_file_path = "./data/m2/intraday_1min_MSFT_60a.csv"  # Dados para alimentar a IA
    real_data_path = "./data/m2/intraday_1min_MSFT_60p.csv"  # Dados reais para comparação no gráfico

    try:
        # Fazer as previsões usando os dados de entrada
        predictions = make_predictions(model_path, scaler_path, csv_file_path, seq_length=30, n_predictions=60)
        print("\nPrevisões para os próximos 60 períodos:")
        print(predictions.head(60))
        
        # Salvar as previsões em um CSV
        predictions.to_csv("predictions.csv", index=False)
        print("Previsões salvas em 'predictions.csv'")

        # Criar e salvar o gráfico de comparação usando os dados reais
        plot_comparison(predictions, real_data_path)

    except Exception as e:
        print(f"Erro ao fazer previsões ou criar gráfico: {str(e)}")