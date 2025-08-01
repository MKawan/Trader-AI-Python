import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from datetime import datetime

current_date = datetime.now().strftime('%Y%m%d-%H%M%S')

# Função para carregar o modelo e fazer previsões futuras
def load_and_predict_future(new_data, real_data_timestamps, model_path='./data_ibm/model/stock_prediction_model_all_features.keras',
                            scaler_params='./data_ibm/model/scaler_params_all_features.npy', window_size=4):
    loaded_model = load_model(model_path)
    scaler_dict = np.load(scaler_params, allow_pickle=True).item()
    scalers = {feature: MinMaxScaler(feature_range=(0,1)) for feature in ['open', 'high', 'low', 'close', 'volume']}
    for feature in features:
        scalers[feature].scale_ = scaler_dict[feature][0]
        scalers[feature].min_ = scaler_dict[feature][1]
    
    # Normalizar os dados de entrada
    scaled_new_data = np.zeros((len(new_data), len(features)))
    for i, feature in enumerate(features):
        scaled_new_data[:, i] = scalers[feature].transform(new_data[feature].values.reshape(-1, 1)).flatten()
    
    # Usar os últimos window_size pontos para iniciar as previsões
    current_input = scaled_new_data[-window_size:].copy()
    predictions = []

    # Gerar previsões para o número de timestamps em real_data_timestamps
    for _ in range(len(real_data_timestamps)):
        input_data = current_input.reshape(1, window_size, len(features))
        pred = loaded_model.predict(input_data, verbose=0)[0]
        predictions.append(pred)
        current_input = np.vstack([current_input[1:], pred])
    
    # Desnormalizar as previsões
    predictions_denorm = np.zeros_like(np.array(predictions))
    for i, feature in enumerate(features):
        predictions_denorm[:, i] = scalers[feature].inverse_transform(
            np.array(predictions)[:, i].reshape(-1, 1)).flatten()
    
    return predictions_denorm

if __name__ == "__main__":
    # Definir features
    features = ['open', 'high', 'low', 'close', 'volume']
    window_size = 4

    # Caminhos dos arquivos
    input_file = './data_ibm/input_output/input_ibm_2025-03-14.csv'
    real_data_file = './data_ibm/input_output/output_ibm_2025-03-14.csv'
    model_path = './data_ibm/model/stock_prediction_model_all_features.keras'
    scaler_params = './data_ibm/model/scaler_params_all_features.npy'
    output_file = f'./data_ibm/predictions/predictions_{current_date}.csv'

    # Carregar os dados de entrada
    new_data = pd.read_csv(input_file)
    if 'timestamp' in new_data.columns:
        new_data['timestamp'] = pd.to_datetime(new_data['timestamp'])
        new_data.set_index('timestamp', inplace=True)
    else:
        dates = pd.date_range(start='2025-03-17', periods=len(new_data), freq='D')
        new_data.index = dates

    # Verificar colunas necessárias no arquivo de entrada
    missing_cols = [col for col in features if col not in new_data.columns]
    if missing_cols:
        raise ValueError(f"As seguintes colunas estão faltando no CSV de entrada: {missing_cols}")

    # Verificar se há dados suficientes para a janela
    if len(new_data) < window_size:
        raise ValueError(f"O arquivo de entrada deve ter pelo menos {window_size} linhas para a janela.")

    # Carregar os dados reais
    real_data = pd.read_csv(real_data_file)
    if 'timestamp' in real_data.columns:
        real_data['timestamp'] = pd.to_datetime(real_data['timestamp'])
        real_data.set_index('timestamp', inplace=True)
    else:
        raise ValueError("O arquivo de dados reais deve conter a coluna 'timestamp'")

    # Verificar colunas necessárias no arquivo de dados reais
    missing_cols_real = [col for col in features if col not in real_data.columns]
    if missing_cols_real:
        raise ValueError(f"As seguintes colunas estão faltando no CSV de dados reais: {missing_cols_real}")

    # Ordenar os timestamps de real_data em ordem decrescente (mais recente para mais antigo)
    real_data = real_data.sort_index(ascending=False)
    prediction_dates = real_data.index  # Usar os timestamps reais diretamente
    print("Timestamps das previsões (baseados em real_data):", prediction_dates[:5])

    # Fazer previsões futuras alinhadas com os timestamps de real_data
    predictions_denorm = load_and_predict_future(new_data, prediction_dates, model_path, scaler_params, window_size)
    predictions_df = pd.DataFrame(predictions_denorm, columns=features, index=prediction_dates)

    # Salvar previsões em CSV
    predictions_df.reset_index().rename(columns={'index': 'timestamp'}).to_csv(output_file, index=False)
    print(f"Previsões salvas em: {output_file}")

    # Visualização 1: Dados de entrada + previsões + dados reais
    for feature in features:
        plt.figure(figsize=(16, 8))
        plt.title(f'Input Data, Predictions and Actual Data - {feature}')
        plt.xlabel('Date', fontsize=18)
        plt.ylabel(f'{feature} Value', fontsize=18)
        plt.plot(new_data.index, new_data[feature], label='Input Data', color='blue')
        plt.plot(predictions_df.index, predictions_df[feature], 
                 label='Predictions', color='orange', linestyle='--')
        if feature in real_data.columns and not real_data[feature].isna().all():
            plt.plot(real_data.index, real_data[feature], 
                     label='Actual Data', color='green')
        plt.legend(loc='lower right')
        plt.savefig(f'./data_ibm/img/input_predictions_actual_{feature}_{current_date}.png')
        # plt.show()

    # Visualização 2: Comparação lado a lado (previsões vs reais)
    for feature in features:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Gráfico 1: Previsões
        ax1.set_title(f'Predictions - {feature}')
        ax1.set_xlabel('Date', fontsize=14)
        ax1.set_ylabel(f'{feature} Value', fontsize=14)
        ax1.plot(predictions_df.index, predictions_df[feature], 
                 color='orange', label='Predictions')
        ax1.legend(loc='lower right')
        
        # Gráfico 2: Dados reais
        ax2.set_title(f'Actual Data - {feature}')
        ax2.set_xlabel('Date', fontsize=14)
        ax2.set_ylabel(f'{feature} Value', fontsize=14)
        if feature in real_data.columns and not real_data[feature].isna().all():
            ax2.plot(real_data.index, real_data[feature], 
                     label='Actual Data', color='green')
        else:
            ax2.text(0.5, 0.5, 'Dados reais indisponíveis', 
                     horizontalalignment='center', verticalalignment='center', fontsize=12)
        ax2.legend(loc='lower right')
        
        plt.suptitle(f'Comparison: Predictions vs Actual Data - {feature}', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(f'./data_ibm/img/comparison_{feature}_{current_date}.png')
        # plt.show()

    # Exibir previsões e valores reais
    print("Previsões e Valores Reais para o período alinhado:")
    for i, date in enumerate(prediction_dates):
        print(f"\nData: {date}")
        for feature in features:
            pred_value = predictions_denorm[i][features.index(feature)]
            real_value = real_data[feature].iloc[i] if (feature in real_data.columns and i < len(real_data)) else 'N/A'
            print(f"{feature} - Previsto: {pred_value:.4f}, Real: {real_value}")