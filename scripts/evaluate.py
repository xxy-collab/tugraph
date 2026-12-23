"""Step 4b/5: Community detection (LPA, Louvain), Node2Vec evaluation, PageRank analysis and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from node2vec import Node2Vec  # noqa: F401  (keep compatibility import order)
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "result"
FIG = ROOT / "figures"
for p in (RES, FIG):
    if not p.exists():
        p.mkdir()

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False

# ------------------------------------------------------------------
# Data & graph
# ------------------------------------------------------------------
nodes = pd.read_csv(ROOT / "tugraph_import" / "nodes.csv", usecols=["id", "target"])
edges = pd.read_csv(RES / "edges_from_tugraph.csv")
G = nx.from_pandas_edgelist(edges, source="src_id", target="dst_id", create_using=nx.Graph())
G.add_nodes_from(nodes["id"].astype(int).tolist())
degree_map = dict(G.degree())
nodes["degree"] = nodes["id"].map(degree_map)

summary = {}
summary["n_nodes"] = G.number_of_nodes()
summary["n_edges_undirected"] = G.number_of_edges()
summary["avg_degree"] = float(np.mean(list(degree_map.values())))
summary["density"] = nx.density(G)
summary["transitivity"] = nx.transitivity(G)
summary["avg_clustering"] = nx.average_clustering(G)
comps = sorted(nx.connected_components(G), key=len, reverse=True)
summary["n_components"] = len(comps)
summary["largest_component"] = len(comps[0])
summary["isolated_nodes"] = sum(1 for n in G.nodes() if G.degree(n) == 0)
summary["n_classes"] = int(nodes["target"].nunique())
print("graph summary:", summary)

# target distribution figure
dist = nodes["target"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar(dist.index.astype(str), dist.values, color="#4C72B0")
ax.set_xlabel("target (country class id)")
ax.set_ylabel("number of users")
ax.set_title("LastFM Asia: label (country class) distribution")
for i, v in enumerate(dist.values):
    ax.text(i, v + 10, str(v), ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "fig_target_distribution.png", dpi=150)
plt.close()

# degree distribution figure
deg = np.array(list(degree_map.values()))
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.hist(deg, bins=60, color="#55A868", edgecolor="white")
ax.set_yscale("log")
ax.set_xlabel("degree")
ax.set_ylabel("count (log scale)")
ax.set_title("Degree distribution (average degree = %.2f)" % summary["avg_degree"])
plt.tight_layout()
plt.savefig(FIG / "fig_degree_distribution.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# Community detection: LPA (custom implementation) & Louvain
# ------------------------------------------------------------------
def lpa(G, seed=42, max_iter=30):
    """Asynchronous Label Propagation Algorithm with random tie-breaking."""
    rng = np.random.default_rng(seed)
    labels = {n: i for i, n in enumerate(G.nodes())}
    iters = 0
    for it in range(max_iter):
        iters = it + 1
        changed = 0
        order = list(G.nodes())
        rng.shuffle(order)
        for n in order:
            nbrs = list(G.neighbors(n))
            if not nbrs:
                continue
            counts = {}
            for nb in nbrs:
                l = labels[nb]
                counts[l] = counts.get(l, 0) + 1
            mx = max(counts.values())
            best = [l for l, c in counts.items() if c == mx]
            new = best[0] if len(best) == 1 else best[int(rng.integers(len(best)))]
            if new != labels[n]:
                labels[n] = new
                changed += 1
        if changed == 0:
            break
    m = {}
    comms = {}
    for n, l in labels.items():
        cid = m.setdefault(l, len(m))
        comms.setdefault(cid, set()).add(n)
    member = {}
    for cid, members in comms.items():
        for n in members:
            member[n] = cid
    return list(comms.values()), member, iters


target_map = dict(zip(nodes["id"], nodes["target"]))
y_true = np.array([target_map[n] for n in G.nodes()])


def community_metrics(communities, member):
    comm_id = np.array([member[n] for n in G.nodes()])
    return {
        "num_communities": len(communities),
        "modularity": float(nx.community.modularity(G, communities)),
        "nmi": float(normalized_mutual_info_score(y_true, comm_id)),
        "ari": float(adjusted_rand_score(y_true, comm_id)),
        "max_community_size": int(max(len(c) for c in communities)),
    }


lpa_runs = []
best_member = None
best_Q = -1
for seed in [42, 43, 44, 45, 46]:
    comms, member, iters = lpa(G, seed=seed, max_iter=100)
    met = community_metrics(comms, member)
    met["seed"] = seed
    met["iterations"] = iters
    lpa_runs.append(met)
    print("LPA seed", seed, met)
    if met["modularity"] > best_Q:
        best_Q = met["modularity"]
        best_member = member
        best_comms = comms

lpa_df = pd.DataFrame(lpa_runs)
lpa_df.to_csv(RES / "community_lpa_runs.csv", index=False)

louvain_comms = nx.community.louvain_communities(G, seed=42)
louvain_member = {n: cid for cid, c in enumerate(louvain_comms) for n in c}
louvain_met = community_metrics(louvain_comms, louvain_member)
louvain_met["seed"] = 42
print("Louvain:", louvain_met)
pd.DataFrame([louvain_met]).to_csv(RES / "community_louvain.csv", index=False)

community_summary = {
    "lpa_runs": lpa_runs,
    "lpa_mean": {k: float(np.mean([r[k] for r in lpa_runs])) for k in
                 ["num_communities", "modularity", "nmi", "ari", "max_community_size"]},
    "lpa_std": {k: float(np.std([r[k] for r in lpa_runs])) for k in
                ["num_communities", "modularity", "nmi", "ari", "max_community_size"]},
    "louvain": louvain_met,
}
with open(RES / "community_summary.json", "w", encoding="utf-8") as f:
    json.dump(community_summary, f, ensure_ascii=False, indent=2)

pd.DataFrame({"id": list(best_member.keys()), "community": list(best_member.values())}).to_csv(
    RES / "lpa_communities.csv", index=False)
pd.DataFrame({"id": list(louvain_member.keys()), "community": list(louvain_member.values())}).to_csv(
    RES / "louvain_communities.csv", index=False)

# community size table for best LPA
comm_sizes = pd.Series([len(c) for c in best_comms]).value_counts().sort_index().reset_index()
comm_sizes.columns = ["community_size", "num_communities"]
comm_sizes.to_csv(RES / "lpa_community_sizes.csv", index=False)
print("LPA community sizes (top 10 largest):", sorted([len(c) for c in best_comms], reverse=True)[:10])

# ------------------------------------------------------------------
# PageRank analysis: comparison with degree
# ------------------------------------------------------------------
pr = pd.read_csv(RES / "tugraph_pagerank.csv")
pr = pr.merge(nodes[["id", "target", "degree"]], on="id", how="left")
pr["rank_pagerank"] = pr["pagerank"].rank(ascending=False, method="min").astype(int)
pr["rank_degree"] = pr["degree"].rank(ascending=False, method="min").astype(int)
spearman = float(pr["pagerank"].corr(pr["degree"], method="spearman"))
pearson_log = float(np.corrcoef(np.log1p(pr["pagerank"]), np.log1p(pr["degree"]))[0, 1])
top_pr10 = set(pr.nsmallest(10, "rank_pagerank")["id"])
top_deg10 = set(pr.nsmallest(10, "rank_degree")["id"])
overlap10 = len(top_pr10 & top_deg10)
pr.to_csv(RES / "pagerank_with_degree.csv", index=False)
pagerank_summary = {
    "spearman_pagerank_vs_degree": spearman,
    "pearson_log_pagerank_vs_degree": pearson_log,
    "top10_overlap": overlap10,
    "top10": pr.sort_values("pagerank", ascending=False).head(10)[
        ["id", "pagerank", "degree", "rank_pagerank", "rank_degree", "target"]
    ].to_dict("records"),
}
with open(RES / "pagerank_summary.json", "w", encoding="utf-8") as f:
    json.dump(pagerank_summary, f, ensure_ascii=False, indent=2)
print("PageRank vs degree: spearman=%.3f, pearson(log)=%.3f, top10 overlap=%d" % (
    spearman, pearson_log, overlap10))

# figure: top 20 PageRank with degree
top20 = pr.sort_values("pagerank", ascending=False).head(20).copy()
fig, ax1 = plt.subplots(figsize=(11, 5))
x = np.arange(len(top20))
bars = ax1.bar(x, top20["pagerank"], color="#4C72B0", label="PageRank")
ax1.set_ylabel("PageRank score", color="#4C72B0")
ax1.set_xlabel("user id")
ax1.set_xticks(x)
ax1.set_xticklabels(top20["id"].astype(str), rotation=45, ha="right", fontsize=8)
ax2 = ax1.twinx()
ax2.plot(x, top20["degree"], color="#C44E52", marker="o", linewidth=1.5, label="degree")
ax2.set_ylabel("degree", color="#C44E52")
ax1.set_title("Top-20 users by PageRank (TuGraph algo.pagerank) vs degree")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
plt.tight_layout()
plt.savefig(FIG / "fig_pagerank_top20.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(pr["degree"], pr["pagerank"], s=8, alpha=0.35, color="#4C72B0")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("degree (log)")
ax.set_ylabel("PageRank (log)")
ax.set_title("PageRank vs degree (Spearman rho = %.3f)" % spearman)
plt.tight_layout()
plt.savefig(FIG / "fig_pagerank_vs_degree.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# Node2Vec evaluation for every available embedding
# ------------------------------------------------------------------
def evaluate_embedding(emb_path: Path):
    tag = emb_path.stem.replace("node2vec_embeddings_", "")
    emb = pd.read_csv(emb_path)
    df = emb.merge(nodes[["id", "target"]], on="id").dropna()
    X = df.filter(regex=r"^z\d+$").to_numpy()
    y = df["target"].to_numpy()
    ids = df["id"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    metrics = {
        "tag": tag,
        "n_features": X.shape[1],
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted")),
    }

    # kNN retrieval
    nn = NearestNeighbors(n_neighbors=21, metric="cosine").fit(X)
    dists, idx = nn.kneighbors(X)
    for k in (5, 10, 20):
        hits = (y[idx[:, 1:k + 1]] == y[:, None]).sum(axis=1)
        metrics[f"precision_at_{k}"] = float(np.mean(hits / k))
    return metrics, report, df, ids, X, y


emb_files = sorted(RES.glob("node2vec_embeddings_*.csv"))
all_metrics = []
best_report = None
base_cache = None
for f in emb_files:
    met, rep, df, ids, X, y = evaluate_embedding(f)
    all_metrics.append(met)
    print("eval", met["tag"], "acc=%.4f macroF1=%.4f P@10=%.4f" % (
        met["accuracy"], met["macro_f1"], met["precision_at_10"]))
    if met["tag"] == "p1_q1_d128":
        best_report = rep
        best_df, best_X, best_y, best_ids = df, X, y, ids

metrics_df = pd.DataFrame(all_metrics).sort_values("tag")
metrics_df.to_csv(RES / "node2vec_metrics.csv", index=False)
if best_report is not None:
    with open(RES / "classification_report_p1_q1_d128.json", "w", encoding="utf-8") as f:
        json.dump(best_report, f, ensure_ascii=False, indent=2)

# ------------------------------------------------------------------
# kNN similar-user example for user 0 (base embedding)
# ------------------------------------------------------------------
if base_cache is None and best_report is not None:
    idx0 = int(np.where(best_ids == 0)[0][0])
    nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(best_X)
    d0, i0 = nn.kneighbors(best_X[idx0:idx0 + 1])
    rows = []
    for dist, j in zip(d0[0][1:], i0[0][1:]):
        rows.append({
            "query_id": int(best_ids[idx0]),
            "neighbor_id": int(best_ids[j]),
            "cosine_similarity": round(float(1 - dist), 4),
            "query_target": int(best_y[idx0]),
            "neighbor_target": int(best_y[j]),
            "is_direct_friend": bool(G.has_edge(int(best_ids[idx0]), int(best_ids[j]))),
        })
    sim_df = pd.DataFrame(rows)
    sim_df.to_csv(RES / "knn_similar_users_user0.csv", index=False)
    print("Top-10 similar users of user 0:\n", sim_df)

# ------------------------------------------------------------------
# Figures: PCA / t-SNE on base embedding (p=1,q=1,d=128)
# ------------------------------------------------------------------
if best_report is not None:
    # PCA
    pca = PCA(n_components=2, random_state=42).fit_transform(best_X)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sc = ax.scatter(pca[:, 0], pca[:, 1], c=best_y, cmap="tab20", s=7, alpha=0.75)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Node2Vec (p=1,q=1,d=128) - PCA colored by target")
    plt.colorbar(sc, ax=ax, label="target")
    plt.tight_layout()
    plt.savefig(FIG / "fig_pca_target.png", dpi=150)
    plt.close()

    # t-SNE
    ts = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
              random_state=42, max_iter=1000).fit_transform(best_X)
    np.save(RES / "tsne_embedding.npy", ts)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sc = ax.scatter(ts[:, 0], ts[:, 1], c=best_y, cmap="tab20", s=7, alpha=0.75)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Node2Vec (p=1,q=1,d=128) - t-SNE colored by target")
    plt.colorbar(sc, ax=ax, label="target")
    plt.tight_layout()
    plt.savefig(FIG / "fig_tsne_target.png", dpi=150)
    plt.close()

    # t-SNE colored by LPA community
    best_df = best_df.copy()
    best_df["community"] = best_df["id"].map(best_member)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sc = ax.scatter(ts[:, 0], ts[:, 1], c=best_df["community"], cmap="tab20", s=7, alpha=0.75)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Node2Vec - t-SNE colored by LPA community")
    plt.colorbar(sc, ax=ax, label="LPA community id")
    plt.tight_layout()
    plt.savefig(FIG / "fig_tsne_lpa_community.png", dpi=150)
    plt.close()

# ------------------------------------------------------------------
# Figure: community graph on Top-200 PageRank induced subgraph
# ------------------------------------------------------------------
pr_top = pr.sort_values("pagerank", ascending=False).head(200)
sub_nodes = pr_top["id"].tolist()
H = G.subgraph(sub_nodes).copy()
pos = nx.kamada_kawai_layout(H)
pr_map = dict(zip(pr["id"], pr["pagerank"]))
sizes = np.array([60 + 18000 * pr_map[n] for n in H.nodes()])
colors = [best_member[n] % 20 for n in H.nodes()]
fig, ax = plt.subplots(figsize=(10, 8))
nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.3, width=0.8, edge_color="#555555")
nx.draw_networkx_nodes(H, pos, ax=ax, node_size=sizes, node_color=colors, cmap="tab20",
                       edgecolors="white", linewidths=0.8, alpha=0.9)
ax.set_title("Top-200 PageRank induced subgraph\nnode size = PageRank, node color = LPA community")
ax.margins(0.08)
ax.axis("off")
plt.tight_layout()
plt.savefig(FIG / "fig_top200_community_graph.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# Parameter sensitivity figure (q values + dims)
# ------------------------------------------------------------------
if len(metrics_df) > 1:
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    labels = metrics_df["tag"].tolist()
    x = np.arange(len(labels))
    ax1.bar(x - 0.18, metrics_df["accuracy"], width=0.36, label="Accuracy", color="#4C72B0")
    ax1.bar(x + 0.18, metrics_df["precision_at_10"], width=0.36, label="Precision@10", color="#DD8452")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20)
    ax1.set_ylim(0, 0.95)
    ax1.set_ylabel("score")
    ax1.set_title("Node2Vec parameter comparison (Logistic Regression / cosine kNN)", pad=12)
    ax1.legend(loc="upper right", ncol=2, frameon=True)
    for i, (a, p) in enumerate(zip(metrics_df["accuracy"], metrics_df["precision_at_10"])):
        ax1.text(i - 0.18, a + 0.012, "%.3f" % a, ha="center", fontsize=8)
        ax1.text(i + 0.18, p + 0.012, "%.3f" % p, ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig_param_sensitivity.png", dpi=150)
    plt.close()

with open(RES / "dataset_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("done. embeddings evaluated:", len(all_metrics))
