"""Cluster the coded collection (coding v5) and test the clusters against the axial codes
and the artists' LGBTQ+ context.

python results/clustering/run_clustering.py [--sweep-only]

1. Song clusters: cosine k-means on each song's initial codes. Artist context enters the
   way the codebook's context rules apply it: a song whose artist lists a gender identity
   or sexual orientation gets the Queer Self-Fashioning (QD) feature for the codes that
   the rules name. Two variants check the effect: without the rules, and with the
   artist's identity group added as a feature.
2. Code clusters: groups the initial codes by how often they share a song and compares
   the groups with the codebook's roll-ups. Each context-rule code is split into its
   uses with and without artist context, to see which codes those uses sit with.
3. The lyrics LDA from results/topic_model, compared with the v5 axial codes and the
   artist context.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SEED = 1
K_VALUES = range(6, 17)
N_INIT = 50
BOOTSTRAPS = 30
SUBSAMPLE = 0.8
PERMUTATIONS = 1000
MIN_CODE_SONGS = 3  # code clustering only
CONTEXT_QD = "QD (artist context)"

# Set after reading the sweep.
FINAL_K = 10
# Hand labels for clusters whose two most common codes misdescribe them, keyed by cluster id at
# FINAL_K and SEED: (label, focused codes that must each be on at least 30% of the cluster's songs).
LABEL_OVERRIDES = {
    5: ("Music, queer play & scene nostalgia (mixed)", ("MU", "QD", "NO", "IR")),
    2: ("Partying & everything else (residual)", ("PS",)),
}


def load():
    df = pd.read_csv(ROOT / "collection.csv", encoding="utf-8-sig")
    book = pd.read_csv(ROOT / "coding/codebook_v5.csv", encoding="utf-8-sig").set_index("code")
    df["initial"] = df.initial_code_keys.str.split()
    df["context"] = df.context_qd_codes.fillna("").str.split()
    df["focused"] = df.focused_code_keys.str.split()
    df["axial"] = [[book.rolls_up_to[f] for f in fs] for fs in df.focused]
    return df, book


def features(df, variant):
    """Binary song x feature matrix, weighted by inverse document frequency."""
    tokens = []
    for _, row in df.iterrows():
        t = set(row.initial)
        if variant in ("context_rule", "identity_feature") and row.context:
            t.add(CONTEXT_QD)
        if variant == "identity_feature":
            t.add(f"artist: {row.lgbtq_context}")
        tokens.append(t)
    vocab = sorted(set().union(*tokens))
    X = np.array([[1.0 if v in t else 0.0 for v in vocab] for t in tokens])
    idf = np.log(len(X) / X.sum(0)) + 1
    return normalize(X * idf), vocab


def cluster(X, k, seed=SEED):
    return KMeans(k, n_init=N_INIT, random_state=seed).fit_predict(X)


def bootstrap_stability(X, k):
    """Mean ARI between the full-data clustering and clusterings of 80% subsamples, on shared songs."""
    rng = np.random.default_rng(SEED)
    full = cluster(X, k)
    scores = []
    for b in range(BOOTSTRAPS):
        idx = rng.choice(len(X), int(SUBSAMPLE * len(X)), replace=False)
        scores.append(adjusted_rand_score(full[idx], cluster(X[idx], k, seed=SEED + b + 1)))
    return float(np.mean(scores)), float(np.std(scores))


def sweep(X):
    rows = []
    for k in K_VALUES:
        labels = cluster(X, k)
        sizes = np.bincount(labels)
        mean_ari, sd_ari = bootstrap_stability(X, k)
        rows.append({"k": k, "silhouette_cosine": silhouette_score(X, labels, metric="cosine"),
                     "bootstrap_ARI_mean": mean_ari, "bootstrap_ARI_sd": sd_ari,
                     "smallest": int(sizes.min()), "largest": int(sizes.max())})
        print(rows[-1])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "k_sweep.csv", index=False)
    print(table.round(3).to_string(index=False))


def describe(df, labels, book, apply_overrides=False):
    """Each cluster's defining codes: share of its songs that carry each focused and initial code."""
    profiles, names = [], {}
    for c in sorted(set(labels)):
        part = df[labels == c]
        focused = pd.Series([f for fs in part.focused for f in fs]).value_counts() / len(part)
        initial = pd.Series([i for is_ in part.initial for i in is_]).value_counts() / len(part)
        top = [f for f in focused.index[:2] if focused[f] >= 0.4] or list(focused.index[:1])
        names[c] = " + ".join(book.name[f] for f in top)
        if apply_overrides and c in LABEL_OVERRIDES:
            label, anchors = LABEL_OVERRIDES[c]
            assert all(focused.get(a, 0) >= 0.3 for a in anchors), f"cluster {c} no longer fits {label!r}: relabel"
            names[c] = label
        profiles.append({
            "cluster": int(c), "label": names[c], "n_songs": int(len(part)),
            "top_focused": {book.name[f]: round(float(v), 2) for f, v in focused.head(5).items()},
            "top_initial": {k: round(float(v), 2) for k, v in initial.head(6).items()},
            "lgbtq_context": part.lgbtq_context.value_counts().to_dict(),
            "context_qd_songs": int((part.context.str.len() > 0).sum()),
            "examples": (part.artist + " - " + part.track.astype(str)).head(5).tolist(),
        })
    # Labels can repeat; number the duplicates.
    seen = {}
    for p in profiles:
        seen[p["label"]] = seen.get(p["label"], 0) + 1
        if list(names.values()).count(p["label"]) > 1:
            p["label"] = f"{p['label']} ({seen[p['label']]})"
            names[p["cluster"]] = p["label"]
    return profiles, names


def permutation_p(truth, labels, observed, score=adjusted_mutual_info_score):
    rng = np.random.default_rng(SEED)
    null = [score(rng.permutation(truth), labels) for _ in range(PERMUTATIONS)]
    return (1 + sum(n >= observed for n in null)) / (PERMUTATIONS + 1)


def compare_axial(df, labels, names, book, prefix):
    rows = []
    for code in book[book.level == "axial"].index:
        truth = df.axial.map(lambda a: code in a).values.astype(int)
        ami = adjusted_mutual_info_score(truth, labels)
        rate = pd.Series(truth).groupby(labels).mean()
        best = rate.idxmax()
        counts = pd.Series(truth).groupby(labels).sum()
        rows.append({"axial_code": code, "n_songs": int(truth.sum()), "AMI": ami,
                     "perm_p": permutation_p(truth, labels, ami),
                     "base_rate": truth.mean(), "most_enriched_cluster": names[best],
                     "enriched_rate": rate[best], "share_in_one_cluster": counts.max() / counts.sum()})
    table = pd.DataFrame(rows).sort_values("AMI", ascending=False)
    table.to_csv(OUT / f"{prefix}_axial_scores.csv", index=False)
    return table


def compare_context(df, labels, names, prefix):
    truth = df.lgbtq_context.values
    table = pd.crosstab(pd.Series([names[l] for l in labels], name="cluster"), pd.Series(truth, name="lgbtq_context"))
    chi2, p, _, _ = chi2_contingency(table)
    cramers_v = float(np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))))
    ami = adjusted_mutual_info_score(truth, labels)
    lgbtq = (truth != "none listed").astype(int)
    rate = pd.Series(lgbtq).groupby([names[l] for l in labels]).agg(["mean", "size"])
    result = {"AMI": ami, "perm_p": permutation_p(truth, labels, ami), "chi2_p": float(p),
              "cramers_v": cramers_v, "base_rate_any_lgbtq": float(lgbtq.mean()),
              "lgbtq_rate_by_cluster": {k: {"rate": round(float(v["mean"]), 2), "n": int(v["size"])}
                                        for k, v in rate.sort_values("mean").iterrows()}}
    table.to_csv(OUT / f"{prefix}_lgbtq_crosstab.csv")
    return result


def heatmap(df, labels, names, book, path):
    codes = list(book[book.level == "axial"].index)
    order = sorted(set(labels), key=lambda c: -np.sum(labels == c))
    share = np.array([[df[labels == c].axial.map(lambda a: code in a).mean() for c in order] for code in codes])
    context = np.array([[(df[labels == c].lgbtq_context == g).mean() for c in order]
                        for g in ("trans/nonbinary", "LGB+ (orientation only)")])
    data = np.vstack([share, context])
    rows = codes + ["Artist: trans/nonbinary", "Artist: LGB+ (orientation only)"]
    fig, ax = plt.subplots(figsize=(1.25 * len(order) + 5, 8))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.axhline(len(codes) - 0.5, color="black", lw=1.5)
    ax.set_xticks(range(len(order)), [f"{names[c]}\n(n={np.sum(labels == c)})" for c in order],
                  rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows)
    for y in range(len(rows)):
        for x in range(len(order)):
            ax.text(x, y, f"{data[y, x]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if data[y, x] > 0.55 else "black")
    ax.set_title("Share of each code cluster's songs with each axial code, and the artist's listed context")
    fig.colorbar(im, label="share of cluster's songs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def code_clusters(df, book):
    """Cluster initial codes by Jaccard co-occurrence; context-rule codes are split by artist context."""
    tokens = []
    for _, row in df.iterrows():
        tokens.append({f"{c} [artist context]" if c in row.context else c for c in row.initial})
    counts = pd.Series([t for ts in tokens for t in ts]).value_counts()
    vocab = sorted(counts[counts >= MIN_CODE_SONGS].index)
    M = np.array([[t in ts for t in vocab] for ts in tokens], dtype=bool)
    inter = M.T.astype(int) @ M.astype(int)
    union = M.sum(0)[:, None] + M.sum(0)[None, :] - inter
    dist = 1 - inter / np.maximum(union, 1)
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), method="average")

    def rollup(token):
        code = token.replace(" [artist context]", "")
        return "QD" if token.endswith("[artist context]") else book.rolls_up_to[code]

    focused = [rollup(t) for t in vocab]
    axial = [book.rolls_up_to[f] for f in focused]
    rng = np.random.default_rng(SEED)
    scores = {}
    for level, truth in (("focused", focused), ("axial", axial)):
        k = len(set(truth))
        found = fcluster(tree, k, criterion="maxclust")
        ami = adjusted_mutual_info_score(truth, found)
        null = [adjusted_mutual_info_score(rng.permutation(truth), found) for _ in range(PERMUTATIONS)]
        scores[level] = {"k": k, "AMI": ami, "ARI": adjusted_rand_score(truth, found),
                         "perm_p": (1 + sum(n >= ami for n in null)) / (PERMUTATIONS + 1)}
    found = fcluster(tree, len(set(axial)), criterion="maxclust")
    neighbours = []
    for i, t in enumerate(vocab):
        near = np.argsort(dist[i])[1:4]
        neighbours.append({"code": t, "n_songs": int(counts[t]), "codebook_focused": focused[i],
                           "codebook_axial": axial[i], "found_group": int(found[i]),
                           "nearest_codes": "; ".join(f"{vocab[j]} ({1 - dist[i, j]:.2f})" for j in near)})
    table = pd.DataFrame(neighbours).sort_values(["found_group", "codebook_axial", "code"])
    table.to_csv(OUT / "code_clusters.csv", index=False)
    return scores, table


def lda_vs_v5(df, book):
    path = ROOT / "results/topic_model/doc_topics.csv"
    if not path.exists():
        return None
    topics = pd.read_csv(path)
    assert (topics.artist.values == df.artist.values).all(), "doc_topics.csv rows don't match collection.csv"
    labels = topics.dominant_topic.values
    rows = []
    for code in book[book.level == "axial"].index:
        truth = df.axial.map(lambda a: code in a).values.astype(int)
        ami = adjusted_mutual_info_score(truth, labels)
        rows.append({"target": code, "AMI": ami, "perm_p": permutation_p(truth, labels, ami)})
    truth = df.lgbtq_context.values
    ami = adjusted_mutual_info_score(truth, labels)
    rows.append({"target": "artist lgbtq_context", "AMI": ami, "perm_p": permutation_p(truth, labels, ami)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "lda_vs_v5.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()
    df, book = load()
    print(df.lgbtq_context.value_counts().to_string())

    X, vocab = features(df, "context_rule")
    print(f"{len(vocab)} features, {X.shape[0]} songs")
    sweep(X)
    if args.sweep_only:
        return

    labels = cluster(X, FINAL_K)
    profiles, names = describe(df, labels, book, apply_overrides=True)
    (OUT / "clusters.json").write_text(json.dumps(profiles, indent=2, ensure_ascii=False))
    out = df.drop(columns=["initial", "context", "focused", "axial"]).copy()
    out["code_cluster"] = [names[l] for l in labels]
    out["code_cluster_id"] = labels
    out.to_csv(OUT / "collection_with_clusters.csv", index=False, encoding="utf-8-sig")

    axial = compare_axial(df, labels, names, book, "main")
    context = compare_context(df, labels, names, "main")
    heatmap(df, labels, names, book, OUT / "clusters_by_axial_and_context.png")
    print(axial.round(3).to_string(index=False))
    print(json.dumps(context, indent=2))

    # Seed stability at FINAL_K.
    runs = [cluster(X, FINAL_K, seed=s) for s in range(1, 11)]
    seed_ari = float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]))
    boot_mean, boot_sd = bootstrap_stability(X, FINAL_K)

    # Context ablation and identity-as-feature variant.
    ablation = {}
    context_songs = (df.context.str.len() > 0).values
    for variant in ("no_context", "identity_feature"):
        Xv, _ = features(df, variant)
        lv = cluster(Xv, FINAL_K)
        _, nv = describe(df, lv, book)
        ablation[variant] = {
            "ARI_vs_main": adjusted_rand_score(labels, lv),
            "ARI_vs_main_context_rule_songs": adjusted_rand_score(labels[context_songs], lv[context_songs]),
            "lgbtq_context": compare_context(df, lv, nv, variant),
            "axial_mean_AMI": float(compare_axial(df, lv, nv, book, variant).AMI.mean()),
        }
    # Where the context-rule songs land in each run.
    placement = pd.DataFrame({"song": (df.artist + " - " + df.track.astype(str))[context_songs].values,
                              "artist_context": df.lgbtq_context[context_songs].values,
                              "context_codes": df.context_qd_codes[context_songs].values,
                              "main_cluster": [names[l] for l in labels[context_songs]]})
    placement.to_csv(OUT / "context_rule_songs.csv", index=False)

    code_scores, code_table = code_clusters(df, book)
    lda = lda_vs_v5(df, book)

    summary = {"final_k": FINAL_K, "n_features": len(vocab), "seed_pairwise_ARI": seed_ari,
               "bootstrap_ARI_mean": boot_mean, "bootstrap_ARI_sd": boot_sd,
               "axial_mean_AMI": float(axial.AMI.mean()), "lgbtq_context": context,
               "ablation": ablation, "code_hierarchy": code_scores}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "lgbtq_context"}, indent=2))
    print(placement.main_cluster.value_counts().to_string())
    print(code_table[code_table.code.str.contains("artist context")].to_string(index=False))
    if lda is not None:
        print(lda.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
