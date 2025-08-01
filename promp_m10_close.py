import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# Função para carregar o modelo e fazer previsões
def generate_predictions(input_file='input.csv', output_file='predictions_close.csv', 
                        model_path='./model/m13/stock_prediction_model.keras', 
                        scaler_params='./model/m13/scaler_params.npy', window_size=4, steps_ahead=3):
    """
    input_file: arquivo CSV com dados de entrada (timestamp, open, high, low, close, volume)
    output_file: arquivo CSV onde as previsões serão salvas
    model_path: caminho do modelo treinado
    scaler_params: caminho dos parâmetros do scaler
    window_size: tamanho da janela usado no treinamento
    steps_ahead: número de previsões futuras a gerar
    """
    
    # Carregar o modelo
    try:
        loaded_model = load_model(model_path)
    except:
        raise Exception("Erro ao carregar o modelo. Verifique se 'stock_prediction_model.keras' existe.")
    
    # Carregar os parâmetros do scaler
    try:
        scale_, min_ = np.load(scaler_params, allow_pickle=True)
        loaded_scaler = MinMaxScaler(feature_range=(0,1))
        loaded_scaler.scale_ = scale_
        loaded_scaler.min_ = min_
    except:
        raise Exception("Erro ao carregar os parâmetros do scaler. Verifique se 'scaler_params.npy' existe.")
    
    # Carregar os dados de entrada
    try:
        input_df = pd.read_csv(input_file)
        if 'timestamp' not in input_df.columns or 'close' not in input_df.columns:
            raise ValueError("O arquivo de entrada deve conter as colunas 'timestamp' e 'close'")
    except:
        raise Exception(f"Erro ao carregar o arquivo de entrada '{input_file}'. Verifique se ele existe e está no formato correto.")
    
    # Preparar os dados de entrada
    close_prices = input_df['close'].values
    timestamps = pd.to_datetime(input_df['timestamp']).values
    
    if len(close_prices) < window_size:
        raise ValueError(f"O arquivo de entrada deve conter pelo menos {window_size} pontos de dados.")
    
    # Normalizar os dados
    close_array = np.array(close_prices).reshape(-1, 1)
    scaled_data = loaded_scaler.transform(close_array)
    
    # Preparar a última janela de dados
    current_sequence = scaled_data[-window_size:].tolist()
    future_predictions = []
    
    # Gerar previsões futuras
    for _ in range(steps_ahead):
        input_data = np.array(current_sequence).reshape(1, window_size, 1)
        next_pred = loaded_model.predict(input_data, verbose=0)
        future_predictions.append(next_pred[0][0])
        current_sequence = current_sequence[1:] + [next_pred[0][0]]
    
    # Converter previsões para a escala original
    future_predictions = loaded_scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1)).flatten()
    
    # Criar timestamps futuros (assumindo o mesmo intervalo médio entre os timestamps de entrada)
    time_diffs = np.diff(timestamps)
    avg_interval = time_diffs.mean() if len(time_diffs) > 0 else pd.Timedelta(minutes=1)
    last_timestamp = timestamps[-1]
    future_timestamps = [last_timestamp + (i + 1) * avg_interval for i in range(steps_ahead)]
    
    # Criar DataFrame com as previsões
    output_df = pd.DataFrame({
        'timestamp': future_timestamps,
        'predicted_close': future_predictions
    })
    
    # Salvar em CSV
    output_df.to_csv(output_file, index=False)
    print(f"Previsões salvas em '{output_file}'")
    
    return output_df

# Exemplo de uso
if __name__ == "__main__":
    # Exemplo de como o input.csv deve ser:
    # timestamp,open,high,low,close,volume
    # 2023-01-31 19:57:00,122.8293,122.8293,122.8293,122.8293,100
    # 2023-01-31 19:56:00,122.8202,122.8293,122.8202,122.8293,286
    # ...
    
    try:
        predictions_df = generate_predictions(
            input_file='./data_ibm/input_output/input_ibm_2025-03-14.csv',
            output_file='./predictions/predictions_close.csv',
            window_size=4,  # Deve corresponder ao usado no treinamento
            steps_ahead=60  # Número de previsões futuras desejadas
        )
        print("\nPrevisões geradas:")
        print(predictions_df)
    except Exception as e:
        print(f"Erro: {str(e)}")
