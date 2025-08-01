import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# Carregar os dados de entrada (já em ordem decrescente)
df = pd.read_csv('./arquivo_imb_2023-01_2024-03.csv')

# Convertendo a coluna timestamp para datetime e definindo como índice
df['timestamp'] = pd.to_datetime(df['timestamp'])
df.set_index('timestamp', inplace=True)

# Preparação dos dados
data = df.filter(['close'])
df_array = np.array(data).reshape(-1, 1)

# Função para prever os próximos 60 minutos a partir do mais recente
def predict_next_60_minutes(model_path='./data_ibm/model/stock_prediction_model_v2.keras', scaler_params='./data_ibm/model/scaler_params_v2.npy', historical_data=None, window_size=60):
    # Carregar o modelo
    loaded_model = load_model(model_path)
    
    # Carregar os parâmetros do scaler
    scale_, min_ = np.load(scaler_params, allow_pickle=True)
    loaded_scaler = MinMaxScaler(feature_range=(0, 1))
    loaded_scaler.scale_ = scale_
    loaded_scaler.min_ = min_
    
    # Usar os primeiros window_size valores (os mais recentes, pois dados estão em ordem decrescente)
    scaled_input = historical_data[:window_size].reshape(-1, 1)  # Primeiros valores = mais recentes
    scaled_input = loaded_scaler.transform(scaled_input)
    
    predictions = []
    current_input = scaled_input.reshape(1, window_size, 1)
    
    # Prever os próximos 60 minutos
    for _ in range(60):
        next_pred = loaded_model.predict(current_input, verbose=0)
        predictions.append(next_pred[0, 0])
        # Atualizar a entrada com a previsão mais recente
        current_input = np.append(current_input[:, 1:, :], next_pred.reshape(1, 1, 1), axis=1)
    
    # Desnormalizar as previsões
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = loaded_scaler.inverse_transform(predictions)
    
    return predictions.flatten()

# Gerar previsões para os próximos 60 minutos
future_predictions = predict_next_60_minutes(historical_data=df_array)

# Criar timestamps futuros (assumindo 1 minuto por intervalo)
last_timestamp = df.index[0]  # O mais recente, pois está no início do DataFrame
future_timestamps = pd.date_range(start=last_timestamp, periods=61, freq='1min')[1:]  # 60 minutos à frente

# Criar DataFrame para as previsões
future_df = pd.DataFrame({
    'timestamp': future_timestamps,
    'predictions': future_predictions
})

# Salvar as previsões em um arquivo CSV
future_df.to_csv('./data_ibm/predictions/predictions_next_60_minutes.csv', index=False)
print("Previsões salvas em '/data_ibm/predictions/predictions_next_60_minutes.csv'")

# Visualização com zoom na transição
plt.figure(figsize=(16, 8))
plt.title('Previsão de Preços de Fechamento (Foco na Transição)', fontsize=20)
plt.xlabel('Data', fontsize=18)
plt.ylabel('Preço de Fechamento', fontsize=18)

# Plotar os primeiros 120 minutos dos dados históricos (mais recentes) + 60 minutos de previsões
plt.plot(df['close'][:120], label='Dados Históricos', color='blue')  # Primeiros 120 = mais recentes
plt.plot(future_df['predictions'], label='Previsões (Próximos 60 Min)', color='red')

plt.legend(loc='lower right')
plt.grid(True)
plt.savefig('./data_ibm/img/transicao_previsoes.png', dpi=300, bbox_inches='tight')
# plt.close()

# Exibir timestamps para verificação
print("Último timestamp dos dados históricos (mais recente):", df.index[0])
print("Primeiro timestamp das previsões:", future_df['timestamp'].iloc[0])
print("Último timestamp das previsões:", future_df['timestamp'].iloc[-1])
print("Previsões para os próximos 60 minutos:")
print(future_df)