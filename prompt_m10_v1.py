import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from datetime import datetime

current_date = datetime.now().strftime('%Y%m%d-%H%M%S')

# Função para carregar o modelo e fazer previsões
def load_and_predict(new_data, model_path='./data_ibm/model/stock_prediction_model_all_features.keras',
                    scaler_params='./data_ibm/model/scaler_params_all_features.npy', window_size=4):
    loaded_model = load_model(model_path)
    scaler_dict = np.load(scaler_params, allow_pickle=True).item()
    scalers = {feature: MinMaxScaler(feature_range=(0,1)) for feature in ['open', 'high', 'low', 'close', 'volume']}
    for feature in features:
        scalers[feature].scale_ = scaler_dict[feature][0]
        scalers[feature].min_ = scaler_dict[feature][1]
    
    scaled_new_data = np.zeros((len(new_data), len(features)))
    for i, feature in enumerate(features):
        scaled_new_data[:, i] = scalers[feature].transform(new_data[feature].values.reshape(-1, 1)).flatten()
    
    predictions = []
    for i in range(len(scaled_new_data) - window_size + 1):
        input_data = scaled_new_data[i:i+window_size]
        input_data = input_data.reshape(1, window_size, len(features))
        pred = loaded_model.predict(input_data, verbose=0)
        predictions.append(pred[0])
    
    predictions_denorm = np.zeros_like(np.array(predictions))
    for i, feature in enumerate(features):
        predictions_denorm[:, i] = scalers[feature].inverse_transform(
            np.array(predictions)[:, i].reshape(-1, 1)).flatten()
    
    return predictions_denorm, scalers

# Carregar os dados de entrada do arquivo CSV
input_file = './data_ibm/input_output/input_ibm_2025-03-14.csv'  # Substitua pelo caminho do seu arquivo CSV
new_data = pd.read_csv(input_file)

# Definir features
features = ['open', 'high', 'low', 'close', 'volume']

# Verificar se há coluna 'timestamp' e configurar o índice
if 'timestamp' in new_data.columns:
    new_data['timestamp'] = pd.to_datetime(new_data['timestamp'])
    new_data.set_index('timestamp', inplace=True)
else:
    dates = pd.date_range(start='2025-03-17', periods=len(new_data), freq='D')
    new_data.index = dates

# Garantir que as colunas necessárias estão presentes
missing_cols = [col for col in features if col not in new_data.columns]
if missing_cols:
    raise ValueError(f"As seguintes colunas estão faltando no CSV: {missing_cols}")

# Fazer previsões
predictions_denorm, scalers = load_and_predict(new_data)

# Criar DataFrame para previsões com datas deslocadas
window_size = 4
prediction_dates = new_data.index[window_size-1:len(new_data.index)]
predictions_df = pd.DataFrame(predictions_denorm, columns=features, index=prediction_dates)

# Salvar previsões em um arquivo CSV com a data atual no nome
output_file = f'./data_ibm/predictions/predictions_{current_date}.csv'
predictions_df.reset_index().rename(columns={'index': 'timestamp'}).to_csv(output_file, index=False)
print(f"Previsões salvas em: {output_file}")

# Visualização 1: Dados de entrada + previsões
for feature in features:
    plt.figure(figsize=(16,8))
    plt.title(f'Input Data and Predictions - {feature}')
    plt.xlabel('Date', fontsize=18)
    plt.ylabel(f'{feature} Value', fontsize=18)
    plt.plot(new_data.index, new_data[feature], label='Input Data', color='blue')
    plt.plot(predictions_df.index, predictions_df[feature], 
             label='Predictions', color='orange', linestyle='--')
    plt.legend(loc='lower right')
    plt.savefig(f'./data_ibm/img/input_predictions_{feature}.png')
    # plt.show()

# Visualização 2: Apenas previsões
for feature in features:
    fig, ax1 = plt.subplots(1, 1, figsize=(10, 8))
    ax1.set_title(f'Predictions - {feature}')
    ax1.set_xlabel('Date', fontsize=14)
    ax1.set_ylabel(f'{feature} Value', fontsize=14)
    ax1.plot(predictions_df.index, predictions_df[feature], 
             color='orange', label='Predictions')
    ax1.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f'./data_ibm/img/predictions_{feature}_{current_date}.png')
    # plt.show()

# Exibir previsões
print("Previsões para todas as features:")
for i, date in enumerate(prediction_dates):
    print(f"\nData: {date}")
    for feature in features:
        print(f"{feature}: {predictions_denorm[i][features.index(feature)]:.4f}")