import requests
import json
import os
import pandas as pd

# Configuração
symbol = 'azul4'
token = '892fb33e8bec98169d77c619f6df6c534cf9558f'
# Define a URL base da API do Ibovfinancials
url = 'https://ibovfinancials.com'

# Define o endpoint específico para consulta de dados históricos
endpoint = '/api/ibov/historical'
start_date = "2024-09-01"
end_date = "2024-09-15"
report_dir = 'data'

# Parâmetros da requisição
params = {
  "symbol": symbol,
  "timeframe": 5,
  "start_date": start_date,
  "end_date": end_date,
  "token": token,
}

# Criar diretório se não existir
os.makedirs(report_dir, exist_ok=True)

# Requisição GET
try:
    response = requests.get(url + endpoint, params=params, timeout=10)
    response.raise_for_status()

    # Converter JSON
    response_json = response.json()

    # Verifica se há dados
    if "data" in response_json and response_json["data"]:
        df = pd.DataFrame(response_json["data"])

        # Salvar como CSV
        report_file = os.path.join(report_dir, f"historical_{symbol}_{start_date}_to_{end_date}.csv")
        df.to_csv(report_file, index=False)

        print(f"Arquivo salvo em: {report_file}")
    else:
        print("Nenhum dado encontrado na resposta.")

except requests.exceptions.RequestException as e:
    print(f"Erro na requisição: {e}")
