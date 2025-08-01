import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

dados_reais = "./data_ibm/input_output/output_ibm_2025-03-14.csv"
dados_previstos = "./predictions/predictions_adjusted_20250317-175640.csv"

# Função para carregar e preparar os dados
def load_csv_data(file_path, name):
    df = pd.read_csv(file_path)
    required_columns = ['timestamp', 'open', 'high', 'low', 'close']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"O arquivo {name} não contém a coluna {col}")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df

# Carrega os três arquivos CSV
try:
    df_real = load_csv_data(dados_reais, 'Dados Reais')
    df_previsto = load_csv_data(dados_previstos, 'Dados Previstos')
    df_comparacao = pd.merge(df_real, df_previsto, 
                           on='timestamp', 
                           suffixes=('_real', '_previsto'))

    # Cria uma figura com 3 subplots verticais
    fig = make_subplots(rows=3, cols=1, 
                       subplot_titles=('Dados Reais', 'Previsão AI', 'Comparação'),
                       vertical_spacing=0.1)

    # Gráfico 1: Dados Reais
    fig.add_trace(
        go.Candlestick(x=df_real['timestamp'],
                      open=df_real['open'],
                      high=df_real['high'],
                      low=df_real['low'],
                      close=df_real['close'],
                      name='Real'),
        row=1, col=1
    )

    # Gráfico 2: Dados Previstos
    fig.add_trace(
        go.Candlestick(x=df_previsto['timestamp'],
                      open=df_previsto['open'],
                      high=df_previsto['high'],
                      low=df_previsto['low'],
                      close=df_previsto['close'],
                      name='Previsto'),
        row=2, col=1
    )

    # Gráfico 3: Comparação
    fig.add_trace(
        go.Candlestick(x=df_comparacao['timestamp'],
                      open=df_comparacao['open_real'],
                      high=df_comparacao['high_real'],
                      low=df_comparacao['low_real'],
                      close=df_comparacao['close_real'],
                      name='Real',
                      increasing_line_color='blue',
                      decreasing_line_color='red'),
        row=3, col=1
    )

    fig.add_trace(
        go.Candlestick(x=df_comparacao['timestamp'],
                      open=df_comparacao['open_previsto'],
                      high=df_comparacao['high_previsto'],
                      low=df_comparacao['low_previsto'],
                      close=df_comparacao['close_previsto'],
                      name='Previsto',
                      increasing_line_color='green',
                      decreasing_line_color='orange'),
        row=3, col=1
    )

    # Atualiza o layout
    fig.update_layout(
        title='Análise de Candlestick: Dados Reais vs Previsão AI',
        height=1200,
        width=1200,
        showlegend=True,
        xaxis_rangeslider_visible=False
    )

    # Atualiza os eixos de cada subplot
    fig.update_xaxes(title_text="Data", row=1, col=1)
    fig.update_xaxes(title_text="Data", row=2, col=1)
    fig.update_xaxes(title_text="Data", row=3, col=1)
    fig.update_yaxes(title_text="Preço", row=1, col=1)
    fig.update_yaxes(title_text="Preço", row=2, col=1)
    fig.update_yaxes(title_text="Preço", row=3, col=1)

    # Salva o gráfico como PNG
    fig.write_image("grafico_candlestick_imb_56.png", 
                   scale=2,  # Aumenta a resolução
                   engine="kaleido")  # Requer instalação do kaleido

    print("Gráfico salvo como 'grafico_candlestick.png'")

except FileNotFoundError as e:
    print(f"Erro: Um dos arquivos CSV não foi encontrado. {e}")
except Exception as e:
    print(f"Erro ao processar os dados: {e}")