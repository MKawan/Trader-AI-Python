import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Caminhos dos arquivos
dados_reais = "./data_ibm/input_output/output_ibm_2025-03-14.csv"
dados_previstos = "./predictions/predictions_adjusted_20250317-192950.csv"

# Função para carregar e preparar os dados
def load_csv_data(file_path, name):
    df = pd.read_csv(file_path)
    required_columns = ['timestamp', 'open', 'high', 'low', 'close']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"O arquivo {name} não contém a coluna {col}")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# Carrega os arquivos CSV e faz o merge
try:
    df_real = load_csv_data(dados_reais, 'Dados Reais')
    df_previsto = load_csv_data(dados_previstos, 'Dados Previstos')
    df_comparacao = pd.merge(df_real, df_previsto, 
                            on='timestamp', 
                            suffixes=('_real', '_previsto'))

    # Cria uma figura com 4 subplots (um para cada variável)
    fig, axs = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
    
    # Lista de variáveis a serem plotadas
    variables = ['open', 'high', 'low', 'close']
    
    # Configura cada subplot
    for i, var in enumerate(variables):
        # Dados reais
        axs[i].plot(df_comparacao['timestamp'], df_comparacao[f'{var}_real'], 
                   label=f'{var.capitalize()} Real', color='blue', linewidth=1.5)
        # Dados previstos
        axs[i].plot(df_comparacao['timestamp'], df_comparacao[f'{var}_previsto'], 
                   label=f'{var.capitalize()} Previsto', color='orange', linewidth=1.5)
        
        # Configurações do subplot
        axs[i].set_title(f'Comparação: {var.capitalize()} Real vs Previsto')
        axs[i].set_ylabel('Preço')
        axs[i].legend()
        axs[i].grid(True, linestyle='--', alpha=0.7)

    # Configura o eixo x apenas no último subplot
    axs[-1].set_xlabel('Timestamp')
    
    # Ajusta o layout para evitar sobreposição
    plt.tight_layout()
    
    # Salva o gráfico como PNG
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    
    plt.savefig(f'./graphics/img/comparacao_open_high_low_close_{current_time}.png', dpi=300, bbox_inches='tight')
    print("Gráfico salvo como 'comparacao_open_high_low_close.png'")
    
    # Opcional: exibe o gráfico
    # plt.show()

except FileNotFoundError as e:
    print(f"Erro: Um dos arquivos CSV não foi encontrado. {e}")
except Exception as e:
    print(f"Erro ao processar os dados: {e}")