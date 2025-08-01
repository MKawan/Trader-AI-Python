import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
import pickle
from datetime import datetime  # Importar para obter o timestamp atual

# Função para preparar dados para previsão
def prepare_input_data(data, seq_length, scaler):
    if isinstance(data, pd.DataFrame):
        data = data[['open', 'high', 'low', 'close']].values
    
    scaled_data = scaler.transform(data)
    
    if len(scaled_data) >= seq_length:
        sequence = scaled_data[-seq_length:]
        return np.array([sequence])
    else:
        raise ValueError(f"Dados insuficientes. É necessário pelo menos {seq_length} pontos de dados.")

# Função para fazer previsões com verificação de tendência
def make_predictions(model_path, scaler_path, input_data, output_csv_path_base, seq_length=120, steps_ahead=1):
    try:
        # Carregar o modelo treinado
        model = keras.models.load_model(model_path)
        print(f"Modelo carregado de: {model_path}")
        
        # Carregar o scaler
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(f"Scaler carregado de: {scaler_path}")
        
        # Preparar os dados de entrada
        X_input = prepare_input_data(input_data, seq_length, scaler)
        
        # Lista para armazenar previsões
        predictions = []
        current_input = X_input.copy()
        
        # Calcular volatilidade histórica para validação
        if isinstance(input_data, pd.DataFrame):
            historical_volatility = input_data['close'].pct_change().std()
        else:
            historical_volatility = np.std(np.diff(input_data[:, 3]) / input_data[:-1, 3])
        
        # Fazer previsões
        for step in range(steps_ahead):
            pred_scaled = model.predict(current_input, verbose=0)
            pred = scaler.inverse_transform(pred_scaled)[0]
            
            # Garantir que as previsões sejam não-negativas (compatível com ReLU na saída)
            pred = np.maximum(pred, 0)
            
            # Verificar se a previsão é realista
            if step > 0:
                last_pred = predictions[-1]
                change = np.abs(pred - last_pred) / last_pred
                if np.any(change > historical_volatility * 5):
                    print(f"Aviso: Previsão ajustada no passo {step+1} devido a variação excessiva")
                    pred = last_pred * (1 + np.sign(pred - last_pred) * historical_volatility * 2)
            
            predictions.append(pred)
            
            if steps_ahead > 1:
                current_input = np.roll(current_input, -1, axis=1)
                current_input[0, -1] = pred_scaled[0]
        
        # Converter previsões para DataFrame
        columns = ['open', 'high', 'low', 'close']
        pred_df = pd.DataFrame(predictions, columns=columns)
        
        # Adicionar coluna datetime começando no minuto seguinte ao mais recente
        if isinstance(input_data, pd.DataFrame) and 'datetime' in input_data.columns:
            # O timestamp mais recente é o primeiro registro (ordem decrescente)
            last_time = pd.to_datetime(input_data['datetime'].iloc[0])
            print(f"Último timestamp de entrada: {last_time}")
        else:
            # Caso 'datetime' não esteja presente, usar a data atual como fallback
            last_time = pd.Timestamp.now().replace(second=0, microsecond=0)
            print("Aviso: Coluna 'datetime' não encontrada. Usando data atual como base:", last_time)
        
        # Intervalo fixo de 1 minuto
        time_delta = pd.Timedelta(minutes=1)
        # Gerar timestamps começando do próximo minuto após o último
        pred_times = [last_time + (i + 1) * time_delta for i in range(steps_ahead)]
        pred_df['datetime'] = pred_times
        
        # Ordenar em ordem decrescente (mais recente para mais antigo)
        pred_df = pred_df.sort_values(by='datetime', ascending=False).reset_index(drop=True)
        
        # Validar ordem dos preços (high >= close >= open >= low)
        pred_df['high'] = pred_df[['open', 'high', 'close']].max(axis=1)
        pred_df['low'] = pred_df[['open', 'low', 'close']].min(axis=1)
        pred_df['open'] = pred_df['open'].clip(lower=pred_df['low'], upper=pred_df['high'])
        pred_df['close'] = pred_df['close'].clip(lower=pred_df['low'], upper=pred_df['high'])
        
        # Reordenar colunas para que 'datetime' seja a primeira
        pred_df = pred_df[['datetime', 'open', 'high', 'low', 'close']]
        
        # Gerar o nome do arquivo com o datetime atual
        current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
        # Construir o nome completo do arquivo
        output_csv_path = f"{output_csv_path_base}_{current_time}.csv"
        full_output_path = f'./predictions/{output_csv_path}'
        
        # Salvar em CSV
        pred_df.to_csv(full_output_path, index=False)
        print(f"Previsões salvas em: {full_output_path}")
        
        return pred_df
            
    except Exception as e:
        print(f"Erro ao fazer previsões: {str(e)}")
        return None

# Exemplo de uso com o modelo treinado anteriormente
if __name__ == "__main__":
    # Caminhos (ajuste conforme seu ambiente)
    model_path = './model/m13/intraday_model_lstm_v14.keras'
    scaler_path = './model/m13/scaler_v14.pkl'
    input_csv = './data/m2/data_input.csv'
    output_csv_base = 'predictions_adjusted'  # Base do nome, sem extensão ou caminho
    
    # Carregar dados de entrada
    df = pd.read_csv(input_csv)
    
    # Fazer previsões para os próximos 120 minutos
    print("Fazendo previsões para os próximos 120 minutos:")
    pred_df = make_predictions(
        model_path, 
        scaler_path, 
        df, 
        output_csv_base,  # Passar a base do caminho
        seq_length=120, 
        steps_ahead=120  # Prever 120 passos à frente
    )
    
    if pred_df is not None:
        print("\nPrevisões ajustadas para os próximos 120 minutos:")
        print(pred_df)