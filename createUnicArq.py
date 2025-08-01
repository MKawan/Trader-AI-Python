import pandas as pd
import os
from datetime import datetime

# Diretório onde estão seus arquivos CSV
diretorio = "./data_ibm"  # Substitua pelo caminho real

# Lista para armazenar todos os dataframes
todos_dfs = []

# Loop através dos meses de 2023-01 até 2025-03
data_inicial = datetime(2023, 1, 1)
data_final = datetime(2025, 3, 1)

current_date = data_inicial
while current_date <= data_final:
    # Formata o nome do arquivo (ajuste conforme o padrão dos seus nomes)
    nome_arquivo = f"intraday_1min_IBM_{current_date.strftime('%Y-%m')}.csv"
    caminho_arquivo = os.path.join(diretorio, nome_arquivo)
    
    # Verifica se o arquivo existe
    if os.path.exists(caminho_arquivo):
        try:
            # Lê o CSV
            df = pd.read_csv(caminho_arquivo)
            # Verifica se as colunas esperadas existem
            colunas_esperadas = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            if all(col in df.columns for col in colunas_esperadas):
                todos_dfs.append(df)
                print(f"Arquivo {nome_arquivo} carregado com sucesso")
            else:
                print(f"Arquivo {nome_arquivo} não tem todas as colunas esperadas")
        except Exception as e:
            print(f"Erro ao ler {nome_arquivo}: {str(e)}")
    
    # Avança para o próximo mês
    current_date = (current_date.replace(day=1) + pd.offsets.MonthEnd(0) + pd.offsets.MonthBegin(1))

# Combina todos os dataframes
if todos_dfs:
    df_final = pd.concat(todos_dfs, ignore_index=True)
    
    # Ordena por timestamp em ordem decrescente
    df_final = df_final.sort_values('timestamp', ascending=False)
    
    # Salva em um novo arquivo
    df_final.to_csv("arquivo_combinado2.csv", index=False)
    print(f"Arquivo combinado criado com {len(df_final)} linhas")
else:
    print("Nenhum arquivo válido encontrado")