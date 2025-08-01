import requests
import pandas as pd

# replace the "demo" apikey below with your own key from https://www.alphavantage.co/support/#api-key
url = 'https://www.alphavantage.co/query?function=TIME_SERIES_INTRADAY&symbol=IBM&interval=1min&apikey=demo'
r = requests.get(url)
data = r.json()
df = pd.DataFrame(data["data"])

# Salvar como CSV
report_file = os.path.join('data', f"historical_{symbol}_{start_date}_to_{end_date}.csv")
df.to_csv(report_file, index=False)

print(data)