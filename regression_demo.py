import os
import requests
import pandas as pd
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

load_dotenv()
TOKEN = os.getenv("TMDB_TOKEN")

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "accept": "application/json"
}

discover_url = "https://api.themoviedb.org/3/discover/movie"

params = {
    "language": "ru-RU",
    "sort_by": "popularity.desc",
    "vote_count.gte": 1000
}

response = requests.get(discover_url, headers=headers, params=params, timeout=10)
response.raise_for_status()

movies = response.json()["results"]

rows = []

for movie in movies[:20]:
    details_url = "https://api.themoviedb.org/3/movie/" + str(movie["id"])
    details = requests.get(details_url, headers=headers, timeout=10).json()

    budget = details.get("budget", 0)
    revenue = details.get("revenue", 0)

    if budget > 0 and revenue > 0:
        rows.append({
            "title": details["title"],
            "budget": budget,
            "revenue": revenue
        })

df = pd.DataFrame(rows)

if len(df) < 2:
    raise SystemExit("Мало фильмов с известными бюджетом и сборами для регрессии.")

print(df)

X = df[["budget"]]
y = df["revenue"]

model = LinearRegression()
model.fit(X, y)                      # обучение на примерах

predictions = model.predict(X)       # использование обученной модели

print("MAE:", mean_absolute_error(y, predictions))

plt.scatter(df["budget"], df["revenue"])
plt.plot(df["budget"], predictions)

plt.xlabel("Budget")
plt.ylabel("Revenue")
plt.title("Budget → Revenue")
plt.show()
