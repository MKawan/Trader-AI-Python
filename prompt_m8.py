import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
import pickle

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
def make_predictions(model_path, scaler_path, input_data, output_csv_path, seq_length=120, steps_ahead=1):
    try:
        # Carregar o modelo treinado
        model = keras.models.load_model(model_path)
        
        # Carregar o scaler
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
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
        print("Previsões brutas:\n", pred_df.head())  # Debug print
        
        # Adicionar timestamp
        if isinstance(input_data, pd.DataFrame) and 'time' in input_data.columns:
            last_time = pd.to_datetime(input_data['time'].iloc[-1])
            time_delta = pd.Timedelta(minutes=1)
            pred_times = [last_time + (i + 1) * time_delta for i in range(steps_ahead)]
            pred_df['time'] = pred_times
        
        # Validar ordem dos preços (high >= close >= open >= low)
        pred_df['high'] = pred_df[['open', 'high', 'close']].max(axis=1)
        pred_df['low'] = pred_df[['open', 'low', 'close']].min(axis=1)
        pred_df['open'] = pred_df['open'].clip(lower=pred_df['low'], upper=pred_df['high'])
        pred_df['close'] = pred_df['close'].clip(lower=pred_df['low'], upper=pred_df['high'])
        print("Previsões ajustadas:\n", pred_df.head())  # Debug print
        
        # Salvar em CSV
        pred_df.to_csv(output_csv_path, index=False)
        print(f"Previsões salvas em: {output_csv_path}")
        
        return pred_df
            
    except Exception as e:
        print(f"Erro ao fazer previsões: {str(e)}")
        return None
# Exemplo de uso
if __name__ == "__main__":
    # Carregar dados
    df = pd.read_csv('./data/m2/data_input.csv')
    
    # Caminhos
    model_path = './model/m9/intraday_model_lstm_v11.keras'
    scaler_path = './model/m9/scaler_m8.pkl'
    output_csv = './predictions/predictions_adjusted.csv'
    
    # Fazer previsões para os próximos 5 minutos
    print("Fazendo previsões para os próximos 5 minutos:")
    pred_df = make_predictions(
        model_path, 
        scaler_path, 
        df, 
        output_csv, 
        seq_length=120, 
        steps_ahead=120
    )
    if pred_df is not None:
        print("\nPrevisões ajustadas para os próximos 5 minutos:")
        print(pred_df)