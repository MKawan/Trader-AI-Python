import pandas as pd
from polygon import RESTClient
from datetime import datetime, timedelta
import time

# Substitua "SUA_CHAVE_API" pela sua chave de API da Polygon.io
API_KEY = "Bz9xg_qlkMl2zzABPnZLpeGnwagpttwm"

def download_stock_data(ticker, start_date, end_date, interval="minute", multiplier=1):
    # Inicializar o cliente da Polygon.io
    client = RESTClient(api_key=API_KEY)
    
    # Converter strings de data para objetos datetime
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    # Lista para armazenar todos os DataFrames
    all_data = []
    
    # Dividir em períodos de 60 dias (limite ajustável conforme o plano)
    current_start = start
    days_per_request = 60  # Pode ser ajustado dependendo do plano
    
    while current_start < end:
        current_end = min(current_start + timedelta(days=days_per_request), end)
        
        print(f"Baixando dados de {current_start.strftime('%Y-%m-%d')} até {current_end.strftime('%Y-%m-%d')}")
        
        try:
            # Baixar dados agregados (1 minuto)
            aggs = client.get_aggs(
                ticker=ticker,
                multiplier=multiplier,
                timespan=interval,
                from_=current_start.strftime('%Y-%m-%d'),
                to=current_end.strftime('%Y-%m-%d'),
                limit=50000  # Limite máximo por requisição
            )
            
            # Converter os dados para DataFrame
            if aggs:
                df = pd.DataFrame(aggs)
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                all_data.append(df[['timestamp', 'close', 'open', 'high', 'low', 'volume']])
            
            # Atualizar a data de início para o próximo período
            current_start = current_end
            
            # Pausa para evitar sobrecarga na API
            time.sleep(1)
            
        except Exception as e:
            print(f"Erro ao baixar dados: {e}")
            current_start = current_end
            time.sleep(5)
    
    # Concatenar todos os DataFrames
    if all_data:
        final_df = pd.concat(all_data)
        # Remover duplicatas baseadas no timestamp
        final_df = final_df.drop_duplicates(subset=['timestamp'])
        return final_df.sort_values('timestamp')
    else:
        return pd.DataFrame()

def format_dataframe(df):
    """Formata o DataFrame para o cabeçalho desejado em minúsculas"""
    # Renomear colunas para o formato desejado
    df = df.rename(columns={
        'timestamp': 'datetime',
        'close': 'price',
        'open': 'open',
        'high': 'high',
        'low': 'low',
        'volume': 'volume'
    })
    # Ajustar o formato do datetime
    df['datetime'] = df['datetime'].dt.strftime('%Y-%m-%d %H:%M:%S')
    return df[['datetime', 'price', 'open', 'high', 'low', 'volume']]

def save_to_csv(df, filename):
    """Salva o DataFrame em um arquivo CSV"""
    df.to_csv(filename, index=False)
    print(f"Dados salvos em {filename}")

def main():
    # Parâmetros configuráveis
    ticker = "AAPL"
    start_date = "2019-01-01"  # Data inicial
    end_date = "2025-03-16"    # Data final
    
    print(f"Baixando dados de {start_date} até {end_date}")
    print("Nota: Você precisa de um plano pago na Polygon.io para acessar dados históricos de 1 minuto desde 2019.")
    
    # Baixar os dados
    df = download_stock_data(ticker, start_date, end_date)
    
    # Verificar se os dados foram baixados com sucesso
    if not df.empty:
        # Formatar o DataFrame
        formatted_df = format_dataframe(df)
        
        print("\nAmostra dos dados formatados:")
        print(formatted_df.head())
        print(f"\nTotal de registros: {len(formatted_df)}")
        
        # Salvar em CSV
        filename = f"{ticker}_1min_{start_date}_{end_date}.csv"
        save_to_csv(formatted_df, filename)
    else:
        print("Nenhum dado foi baixado. Verifique sua chave API ou o período solicitado.")

if __name__ == "__main__":
    main()