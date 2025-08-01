import requests
import time
from datetime import datetime, timedelta

# URL base da Alpha Vantage
base_url = "https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY&symbol=MSFT&interval=1min&outputsize=full&datatype=csv"

# Lista de 8 tokens API (use os seus reais)
api_keys = [
    "TUNXCTDBR8CH5XWZ",
    "U7WG0Q03B7Y2U23T",
    "4HYPA1BSOY4MPL6N",

]

# Lista com os 18 primeiros proxies da sua lista
proxy_list = [
    "72.10.160.173:21679",    # CA - Canada
    "192.9.188.22:8182",      # AU - Australia
    "187.28.39.178:80",       # BR - Brazil
    "139.59.1.14:80",         # IN - India
    "3.10.93.50:80",          # GB - United Kingdom
    "50.223.246.237:80",      # US - United States
    "32.223.6.94:80",         # US - United States
    "15.236.106.236:3128",    # FR - France
    "44.218.183.55:80",       # US - United States
    "50.174.7.153:80",        # US - United States
    "50.232.104.86:80",       # US - United States
    "50.239.72.16:80",        # US - United States
    "50.239.72.19:80",        # US - United States
    "66.191.31.158:80",       # US - United States
    "54.67.125.45:3128",      # US - United States
    "184.169.154.119:80",     # US - United States
    "91.107.154.214:80",      # DE - Germany
    "18.169.83.87:1080"       # GB - United Kingdom
]

print("Lista de proxies:")
for i, proxy in enumerate(proxy_list, 1):
    print(f"{i}. {proxy}")
print("\nLista de tokens API:")
for i, key in enumerate(api_keys, 1):
    print(f"{i}. {key}")

# Função para gerar a lista de meses
def generate_month_list(start_date, end_date):
    start = datetime.strptime(start_date, "%Y-%m")
    end = datetime.strptime(end_date, "%Y-%m")
    months = []
    current = start
    while current <= end:
        months.append(current.strftime("%Y-%m"))
        current = (current.replace(day=1) + timedelta(days=32)).replace(day=1)
    return months

# Função para baixar o arquivo CSV para um mês
def download_month_data(base_url, month, proxy_list, api_keys, output_file):
    success = False
    attempt = 0
    max_attempts = max(len(proxy_list), len(api_keys))
    
    while not success and attempt < max_attempts:
        proxy_index = attempt % len(proxy_list)
        token_index = attempt % len(api_keys)
        
        proxy = proxy_list[proxy_index]
        apikey = api_keys[token_index]
        
        url = f"{base_url}&month={month}&apikey={apikey}"
        
        proxies = {
            "http": f"http://{proxy}",
            "https": f"http://{proxy}"
        }
        
        print(f"Tentativa {attempt + 1}/{max_attempts} para {month} - Proxy: {proxy} - Token: {apikey}")
        
        try:
            response = requests.get(url, proxies=proxies, timeout=15)  # Aumentei o timeout para 15s
            response.raise_for_status()
            
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(response.text)
            print(f"Arquivo para {month} baixado com sucesso e salvo como '{output_file}'")
            success = True
        
        except requests.exceptions.RequestException as e:
            print(f"Erro na tentativa {attempt + 1} para {month}: Proxy {proxy}, Token {apikey} - {e}")
            attempt += 1
            time.sleep(2)
        
    return success

# Função principal
def download_all_months(start_date, end_date, proxy_list, api_keys):
    months = generate_month_list(start_date, end_date)
    print(f"\nBaixando dados de {start_date} até {end_date} ({len(months)} meses no total)")
    
    for month in months:
        output_file = f"msft_{month}.csv"
        print(f"\nIniciando download para {month}...")
        success = download_month_data(base_url, month, proxy_list, api_keys, output_file)
        
        if not success:
            print(f"Falha ao baixar dados para {month} após todas as tentativas.")
            break
        
        print("Aguardando 12 segundos para a próxima requisição...")
        time.sleep(12)

# Executar
if __name__ == "__main__":
    start_date = "2023-01"
    end_date = "2025-03"
    download_all_months(start_date, end_date, proxy_list, api_keys)