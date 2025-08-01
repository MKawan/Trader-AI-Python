import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import time

def download_stock_data(ticker, start_date, end_date, interval='1m', days_per_request=8):
    # Converter strings de data para objetos datetime
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    # Verificar se o período total excede o limite suportado
    if (end - start).days > 8:
        print(f"Aviso: Para intervalo de 1 minuto, o yfinance só suporta até 8 dias por requisição.")
        print(f"O código dividirá o período em blocos de {days_per_request} dias.")
    
    # Lista para armazenar todos os DataFrames
    all_data = []
    
    # Dividir em períodos de 'days_per_request' dias (8 para 1m)
    current_start = start
    
    while current_start < end:
        # Calcular a data final do período (máximo 8 dias)
        current_end = min(current_start + timedelta(days=days_per_request), end)
        
        print(f"Baixando dados de {current_start.strftime('%Y-%m-%d')} até {current_end.strftime('%Y-%m-%d')}")
        
        try:
            # Baixar os dados do período atual
            stock_data = yf.download(
                ticker,
                start=current_start.strftime('%Y-%m-%d'),
                end=current_end.strftime('%Y-%m-%d'),
                interval=interval,
                prepost=False,
                threads=True
            )
            
            # Adicionar os dados à lista se não estiver vazio
            if not stock_data.empty:
                all_data.append(stock_data)
            else:
                print(f"Nenhum dado disponível para {current_start.strftime('%Y-%m-%d')} até {current_end.strftime('%Y-%m-%d')}")
            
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
        # Remover duplicatas baseadas no índice (timestamp)
        final_df = final_df[~final_df.index.duplicated(keep='first')]
        return final_df.sort_index()
    else:
        return pd.DataFrame()

def format_dataframe(df):
    """Formata o DataFrame para o cabeçalho desejado em minúsculas e ajusta o datetime"""
    # Renomear colunas e selecionar apenas as desejadas
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df = df.rename(columns={'Close': 'price'})  # Price será o mesmo que Close
    df = df[['price', 'Open', 'High', 'Low', 'Volume']]  # Ordem desejada
    
    # Ajustar o índice (datetime) para remover o fuso horário e manter apenas data e hora
    df.index = df.index.strftime('%Y-%m-%d %H:%M:%S')
    
    # Adicionar a coluna datetime como primeira coluna e renomear colunas para minúsculas
    df.reset_index(inplace=True)
    df.columns = ['datetime', 'price', 'open', 'high', 'low', 'volume']
    
    return df

def save_to_csv(df, filename):
    """Salva o DataFrame em um arquivo CSV"""
    df.to_csv(filename, index=False)
    print(f"Dados salvos em {filename}")

def main():
    # Parâmetros configuráveis
    ticker = "AAPL"
    start_date = "2019-01-02"  # Data inicial personalizada
    end_date = "2025-03-14"    # Data final personalizada
    
    print(f"Baixando dados de {start_date} até {end_date}")
    print(f"Nota: Para intervalo de 1 minuto, o yfinance só fornece dados recentes (últimos 8 dias a partir da data atual).")
    print(f"Se as datas forem muito antigas, os dados podem não estar disponíveis.")
    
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
        filename = f"./getDATA/data/{ticker}_1min_{start_date}_{end_date}.csv"
        save_to_csv(formatted_df, filename)
    else:
        print("Nenhum dado foi baixado.")

if __name__ == "__main__":
    main()