import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

dados_reais = "./data_ibm/input_output/output_ibm_2025-03-14.csv"
dados_previstos = "./predictions/predictions_adjusted_20250317-192950.csv"

# Função para carregar e preparar os dados
def load_csv_data(file_path, name):
    df = pd.read_csv(file_path)
    # Assegura que as colunas necessárias existem
    required_columns = ['timestamp', 'open', 'high', 'low', 'close']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"O arquivo {name} não contém a coluna {col}")
    # Converte datetime para o formato correto
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# Carrega os dois arquivos CSV e cria a comparação
try:
    df_real = load_csv_data(dados_reais, 'Dados Reais')
    df_previsto = load_csv_data(dados_previstos, 'Dados Previstos')
    
    # Usa o datetime do arquivo real como base para a junção
    df_comparacao = pd.merge(df_real, df_previsto, 
                           on='timestamp', 
                           suffixes=('_real', '_previsto'),
                           how='left')  # Mantém todos os datetimes reais

    # Verifica se há dados previstos após o merge
    if df_comparacao[['open_previsto', 'high_previsto', 'low_previsto', 'close_previsto']].isna().all().all():
        print("Aviso: Nenhum dado previsto foi encontrado após o merge. Verifique os datetimes nos arquivos.")
    else:
        print(f"Dados previstos encontrados para {len(df_comparacao.dropna(subset=['open_previsto']))} pontos.")

    # Cria uma figura com apenas 1 gráfico
    fig = go.Figure()

    # Adiciona candlestick dos dados reais (com opacidade reduzida)
    fig.add_trace(
        go.Candlestick(x=df_comparacao['timestamp'],
                      open=df_comparacao['open_real'],
                      high=df_comparacao['high_real'],
                      low=df_comparacao['low_real'],
                      close=df_comparacao['close_real'],
                      name='Real',
                      increasing_line_color='blue',
                      decreasing_line_color='red',
                      opacity=0.6)  # Adiciona transparência
    )

    # Adiciona candlestick das previsões da AI sobreposto (com opacidade reduzida)
    fig.add_trace(
        go.Candlestick(x=df_comparacao['timestamp'],
                      open=df_comparacao['open_previsto'],
                      high=df_comparacao['high_previsto'],
                      low=df_comparacao['low_previsto'],
                      close=df_comparacao['close_previsto'],
                      name='Previsto',
                      increasing_line_color='green',
                      decreasing_line_color='orange',
                      opacity=0.6)  # Adiciona transparência
    )

    # Atualiza o layout
    fig.update_layout(
        title='Comparação de Candlestick: Dados Reais vs Previsão AI',
        height=800,
        width=1200,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        xaxis_title="Data",
        yaxis_title="Preço"
    )

    # Salva o gráfico como PNG
    current_time = datetime.now().strftime('%Y%m%d-%H%M%S')
    fig.write_image(f"grafico_comparacao_candlestick4_{current_time}.png", 
                   scale=2,  # Aumenta a resolução
                   engine="kaleido")  # Requer instalação do kaleido
    
    print("Gráfico salvo como 'grafico_comparacao_candlestick.png'")

except FileNotFoundError as e:
    print(f"Erro: Um dos arquivos CSV não foi encontrado. {e}")
except Exception as e:
    print(f"Erro ao processar os dados: {e}")