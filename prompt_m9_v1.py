import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
import pickle
from datetime import datetime

# Função para preparar dados para previsão
def prepare_input_data(data, seq_length, scaler_prices, scaler_volume):
    if isinstance(data, pd.DataFrame):
        prices = data[['open', 'high', 'low', 'close']].values
        volume = data['volume'].values.reshape(-1, 1)
    else:
        prices = data[:, :4]  # open, high, low, close
        volume = data[:, 4].reshape(-1, 1)  # volume
    
    volume_log = np.log1p(volume)
    prices_scaled = scaler_prices.transform(prices)
    volume_scaled = scaler_volume.transform(volume_log)
    data_scaled = np.hstack((prices_scaled, volume_scaled))
    
    if len(data_scaled) >= seq_length:
        sequence = data_scaled[-seq_length:]
        return np.array([sequence])
    else:
        raise ValueError(f"Dados insuficientes. É necessário pelo menos {seq_length} pontos de dados.")

# Função para fazer previsões
def make_predictions(model_path, scaler_prices_path, scaler_volume_path, input_data, output_csv_path_base, seq_length=60, steps_ahead=1):
    try:
        model = keras.models.load_model(model_path)
        print(f"Modelo carregado de: {model_path}")
        
        with open(scaler_prices_path, 'rb') as f:
            scaler_prices = pickle.load(f)
        with open(scaler_volume_path, 'rb') as f:
            scaler_volume = pickle.load(f)
        print(f"Scalers carregados de: {scaler_prices_path} e {scaler_volume_path}")
        
        X_input = prepare_input_data(input_data, seq_length, scaler_prices, scaler_volume)
        predictions = []
        current_input = X_input.copy()
        
        if isinstance(input_data, pd.DataFrame):
            historical_volatility = input_data['close'].pct_change().std()
        else:
            historical_volatility = np.std(np.diff(input_data[:, 3]) / input_data[:-1, 3])
        
        for step in range(steps_ahead):
            pred_prices_scaled, pred_volume_scaled = model.predict(current_input, verbose=0)
            pred_prices = scaler_prices.inverse_transform(pred_prices_scaled)
            pred_volume = np.expm1(scaler_volume.inverse_transform(pred_volume_scaled))
            pred = np.hstack((pred_prices, pred_volume))[0]
            
            pred = np.maximum(pred, 0)
            if step > 0:
                last_pred = predictions[-1]
                change = np.abs(pred - last_pred) / last_pred
                if np.any(change > historical_volatility * 5):
                    print(f"Aviso: Previsão ajustada no passo {step+1} devido a variação excessiva")
                    pred = last_pred * (1 + np.sign(pred - last_pred) * historical_volatility * 2)
            
            predictions.append(pred)
            
            if steps_ahead > 1:
                pred_prices_scaled_next = scaler_prices.transform(pred_prices)
                pred_volume_log_next = np.log1p(pred_volume)
                pred_volume_scaled_next = scaler_volume.transform(pred_volume_log_next)
                pred_scaled_next = np.hstack((pred_prices_scaled_next, pred_volume_scaled_next))
                current_input = np.roll(current_input, -1, axis=1)
                current_input[0, -1] = pred_scaled_next[0]
        
        columns = ['open', 'high', 'low', 'close', 'volume']
        pred_df = pd.DataFrame(predictions, columns=columns)
        
        if isinstance(input_data, pd.DataFrame) and 'timestamp' in input_data.columns:
            last_time = pd.to_datetime(input_data['timestamp'].iloc[-1])  # Último timestamp após ordenação crescente
            print(f"Último timestamp de entrada: {last_time}")
        else:
            last_time = pd.Timestamp.now().replace(second=0, microsecond=0)
            print("Aviso: Coluna 'timestamp' não encontrada. Usando data atual como base:", last_time)
        
        time_delta = pd.Timedelta(minutes=1)
        pred_times = [last_time + (i + 1) * time_delta for i in range(steps_ahead)]
        pred_df = pred_df.iloc[::-1].reset_index(drop=True)
        pred_df['timestamp'] = pred_times[::-1]
        
        pred_df['high'] = pred_df[['open', 'high', 'close']].max(axis=1)
        pred_df['low'] = pred_df[['open', 'low', 'close']].min(axis=1)
        pred_df['open'] = pred_df['open'].clip(lower=pred_df['low'], upper=pred_df['high'])
        pred_df['close'] = pred_df['close'].clip(lower=pred_df['low'], upper=pred_df['high'])
        
        pred_df = pred_df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        # Limitar a 4 casas decimais após o ponto
        pred_df[['open', 'high', 'low', 'close', 'volume']] = pred_df[['open', 'high', 'low', 'close', 'volume']].round(4)
        
        current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
        output_csv_path = f"{output_csv_path_base}_{current_time}.csv"
        full_output_path = f'./predictions/{output_csv_path}'
        
        pred_df.to_csv(full_output_path, index=False)
        print(f"Previsões salvas em: {full_output_path}")
        
        return pred_df
            
    except Exception as e:
        print(f"Erro ao fazer previsões: {str(e)}")
        return None

if __name__ == "__main__":
    model_path = './model/imb/intraday_model_v01_m2_p60.keras'
    scaler_prices_path = './model/imb/scaler_prices_v01_m2_p60.pkl'
    scaler_volume_path = './model/imb/scaler_volume_v01_m2_p60.pkl'
    input_csv = './data_ibm/input_output/input_ibm_2025-03-14.csv'
    output_csv_base = 'predictions_adjusted'
    
    df = pd.read_csv(input_csv)
    df = df.sort_values('timestamp').reset_index(drop=True)  # Ordem crescente para o modelo
    
    print("Fazendo previsões para os próximos 60 minutos:")
    pred_df = make_predictions(
        model_path, 
        scaler_prices_path, 
        scaler_volume_path, 
        df, 
        output_csv_base,
        seq_length=60,
        steps_ahead=60
    )
    
    if pred_df is not None:
        print("\nPrevisões ajustadas para os próximos 60 minutos:")
        print(pred_df.head())