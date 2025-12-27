import pandas as pd
import numpy as np
import json
import os
import time
import matplotlib.pyplot as plt
import networkx as nx

from itertools import combinations

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# Setup
# =========================================================
os.makedirs("reports", exist_ok=True)


# =========================================================
# PART 1 – Advanced Analytics (Rating Prediction)
# =========================================================
print("\n=== Advanced Analytics ===")

df = pd.read_csv("movies_clean.csv")

# Convert list-like columns to strings safely
for col in ["genres", "directors", "cast", "stars", "actors"]:
    if col in df.columns:
        df[col] = df[col].astype(str)

# Handle missing values
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna("Unknown")

# Target
y = df["rating"]
X = df.drop(columns=["rating", "title", "id"], errors="ignore")

# Preprocessing
num_features = X.select_dtypes(include=np.number).columns
cat_features = X.select_dtypes(exclude=np.number).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def evaluate(model, name):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    return [name, rmse, r2, train_time]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Neural Network": MLPRegressor(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=42
    )
}

results = []

for name, model in models.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])
    results.append(evaluate(pipe, name))

res_df = pd.DataFrame(
    results,
    columns=["Model", "RMSE", "R2", "Train Time"]
)

res_df.to_csv("reports/regression_model_comparison.csv", index=False)
print(res_df)

# Plot RMSE
res_df.plot(x="Model", y="RMSE", kind="bar", title="RMSE Comparison")
plt.tight_layout()
plt.savefig("reports/rmse.png")
plt.close()


# =========================================================
# PART 2 – Network Analysis (Actor Collaboration)
# =========================================================
print("\n=== Network Analysis ===")

with open("IMDB_crawled.json", encoding="utf-8") as f:
    movies = json.load(f)

G = nx.Graph()

# Build actor network (robust key detection)
for m in movies:
    cast = (
        m.get("cast")
        or m.get("stars")
        or m.get("actors")
        or m.get("actors_list")
        or m.get("stars_list")
        or []
    )

    if not isinstance(cast, list) or len(cast) < 2:
        continue

    for a, b in combinations(cast, 2):
        if G.has_edge(a, b):
            G[a][b]["weight"] += 1
        else:
            G.add_edge(a, b, weight=1)

print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

if G.number_of_nodes() == 0:
    print("Graph is empty — skipping centrality and visualization.")
else:
    degree = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G)

    largest_cc = max(nx.connected_components(G), key=len)
    G_cc = G.subgraph(largest_cc)

    eigen = nx.eigenvector_centrality(G_cc, max_iter=1000)

    centrality = pd.DataFrame({
        "degree": pd.Series(degree),
        "betweenness": pd.Series(betweenness),
        "eigenvector": pd.Series(eigen)
    }).fillna(0)

    centrality.to_csv("reports/actor_centrality.csv")
    print("Centrality metrics saved.")

    top_actors = centrality.sort_values(
        by="degree", ascending=False
    ).head(50).index

    sub = G.subgraph(top_actors)

    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(sub, seed=42)
    nx.draw_networkx_nodes(sub, pos, node_size=40)
    nx.draw_networkx_edges(sub, pos, alpha=0.3)
    plt.title("Top 50 Actor Collaboration Network")
    plt.axis("off")
    plt.savefig("reports/actor_network.png")
    plt.close()

    print("Actor network visualization saved.")


# =========================================================
# PART 3 – Recommendation System (Separated)
# =========================================================
print("\n=== Recommendation System ===")

def safe_col(df, col):
    return df[col].astype(str) if col in df.columns else ""

df["content"] = (
    safe_col(df, "genres") + " " +
    safe_col(df, "directors") + " " +
    safe_col(df, "cast") + " " +
    safe_col(df, "stars") + " " +
    safe_col(df, "actors")
)

tfidf = TfidfVectorizer(stop_words="english")
X_tfidf = tfidf.fit_transform(df["content"])
similarity = cosine_similarity(X_tfidf)

def recommend(title, top_n=5):
    if title not in df["title"].values:
        return None
    idx = df[df["title"] == title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]
    return df.iloc[[i for i, _ in scores]][["title", "rating"]]

example = df["title"].iloc[0]
print("\nRecommendations for:", example)
print(recommend(example))


# =========================================================
# DONE
# =========================================================
print("\n=== Phase 3 Completed Successfully === ✅")
