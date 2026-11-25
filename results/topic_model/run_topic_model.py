"""Unsupervised LDA topic model of the hyperpop lyrics, compared with axial_codes.

Run from anywhere: python results/topic_model/run_topic_model.py [--sweep-only]
"""
import argparse
import json
import random
import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from gensim import corpora
from gensim.models import CoherenceModel, LdaModel
from nltk.corpus import stopwords
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SEED = 1
K_VALUES = [4, 6, 8, 10, 12, 15]
PASSES = 50
NO_BELOW, NO_ABOVE = 3, 0.5
THRESHOLD = 0.3
STABILITY_SEEDS = range(1, 11)

# Set after reading the sweep. Keys are topic ids at FINAL_K with SEED.
FINAL_K = 10
# topic id: (suggested label, word that must stay in the topic's top 15)
LABELS = {
    0: ("Pop life & keeping up", "pop"),
    1: ("Punches & promises", "punch"),
    2: ("Night & time", "night"),
    3: ("Thinking & dancing (French-mixed)", "c'est"),
    4: ("Party & profanity", "party"),
    5: ("Loneliness & wanting", "lonely"),
    6: ("Baby & crazy", "crazy"),
    7: ("Love & falling", "love"),
    8: ("Begging & hating", "begging"),
    9: ("Kill & bitch bravado", "kill"),
}

BOILERPLATE = {"read", "more", "user-contributed", "creative", "commons", "last.fm", "lastfm"}
BOILERPLATE_PHRASES = ["read more on last.fm", "read more", "user-contributed", "creative commons", "last.fm"]
# word_tokenize splits contractions into these fragments.
FRAGMENTS = {"'s", "n't", "'m", "'re", "'ll", "'ve", "'d", "ca", "wo", "ai", "gon", "na", "wan", "ta", "got", "'cause",
             "'em", "cause", "ya", "'bout", "y'all", "let", "im", "dont", "cant", "ima", "i'ma", "em", "lem", "gim"}
# Sung filler with no topical content.
VOCABLES = {"yeah", "oh", "uh", "ah", "ooh", "la", "na", "hey", "ay", "ayy", "huh", "mm", "woah", "whoa", "da", "ha",
            "ooh-ooh", "eh", "yuh", "doo", "ba", "woo", "ohh", "oh-oh", "na-na"}
LETTER = re.compile(r"[A-Za-z]")
LRC_TIME = re.compile(r"\[\d+:\d+(?:\.\d+)?\]")


def normalize(text):
    return str(text).lower().replace("’", "'").replace("‘", "'").replace("⁠", "")


def title_variants(name):
    """The name plus the name without its parenthetical or feature credit."""
    name = normalize(name)
    bare = re.sub(r"[\(\[].*?[\)\]]", "", name)
    bare = re.split(r"\s+(?:feat\.?|ft\.?)\s+", bare)[0]
    return {v.strip() for v in (name, bare) if v.strip()}


def build_stopwords(df, use_titles=True):
    words = set(stopwords.words("english")) | FRAGMENTS | VOCABLES
    for language in ("spanish", "german", "french"):
        words |= set(stopwords.words(language))
    words |= BOILERPLATE
    names = set().union(*(title_variants(n) for n in df.artist.unique()))
    if use_titles:
        names |= set().union(*(title_variants(n) for n in df.track.unique()))
    # A one-word name is a stopword. A longer name is removed as a whole phrase,
    # so that its ordinary component words survive elsewhere.
    phrases = {n for n in names if len(nltk.word_tokenize(n)) > 1}
    words |= names - phrases
    phrases = sorted((p for p in phrases if len(p) > 3), key=lambda p: (-len(p), p))
    return words, phrases


def build_docs(df, use_titles=True):
    stop, phrases = build_stopwords(df, use_titles)
    phrase_re = re.compile("|".join(r"(?<!\w)" + re.escape(p) + r"(?!\w)" for p in BOILERPLATE_PHRASES + phrases))
    docs = []
    for text in df.lyrics.fillna(""):
        text = phrase_re.sub(" ", LRC_TIME.sub(" ", normalize(text)))
        docs.append([t for t in nltk.word_tokenize(text) if t not in stop and LETTER.search(t) and len(t) > 1])
    return docs


def build_corpus(docs):
    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)
    return dictionary, [dictionary.doc2bow(d) for d in docs]


def fit(corpus, dictionary, k, seed=SEED):
    return LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, passes=PASSES, alpha="auto", random_state=seed)


def topic_matrix(model, corpus):
    out = np.zeros((len(corpus), model.num_topics))
    for i, bow in enumerate(corpus):
        for t, p in model.get_document_topics(bow, minimum_probability=0.0):
            out[i, t] = p
    return out


def coherence(model, docs, dictionary):
    return CoherenceModel(model=model, texts=docs, dictionary=dictionary, coherence="c_v", topn=10,
                          processes=1).get_coherence()


def sweep(docs, dictionary, corpus, names):
    rows = []
    for k in K_VALUES:
        model = fit(corpus, dictionary, k)
        probs = topic_matrix(model, corpus)
        dom, top = probs.argmax(1), probs.max(1)
        sizes = np.bincount(dom, minlength=k)
        rows.append({"k": k, "c_v": coherence(model, docs, dictionary), "share_assigned": float((top >= THRESHOLD).mean()),
                     "smallest_topic": int(sizes.min()), "largest_topic": int(sizes.max())})
        print(f"\n=== k={k} c_v={rows[-1]['c_v']:.4f} assigned={rows[-1]['share_assigned']:.2f}")
        for t in range(k):
            print(f"topic {t} (n={sizes[t]}): " + " ".join(w for w, _ in model.show_topic(t, topn=10)))
            for i in probs[:, t].argsort()[::-1][:3]:
                print(f"      {probs[i, t]:.2f} {names[i]}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "k_sweep.csv", index=False)
    print("\n" + table.to_string(index=False))


def split_codes(value):
    return [c.strip() for c in str(value).split(";") if c.strip()]


def compare_axial(df, facet, ids, probs, names, order):
    codes = sorted({c for v in df.axial_codes for c in split_codes(v)})
    has = pd.DataFrame({c: df.axial_codes.map(lambda v: c in split_codes(v)) for c in codes})
    crosstab = pd.DataFrame({t: has[(facet == t).values].sum() for t in order})
    crosstab.index.name = "axial_code"
    crosstab.to_csv(OUT / "crosstab_axial_codes.csv")

    share = crosstab / [max(1, int((facet == t).sum())) for t in order]
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 6, 7))
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order)), [f"{t}\n(n={int((facet == t).sum())})" for t in order], rotation=35, ha="right")
    ax.set_yticks(range(len(codes)), [c.split(":")[0] for c in codes])
    for y in range(len(codes)):
        for x in range(len(order)):
            v = share.values[y, x]
            ax.text(x, y, f"{crosstab.values[y, x]}\n{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "black")
    ax.set_title("Songs with each axial code, by topic facet (count and share of topic)")
    fig.colorbar(im, label="share of topic's songs")
    fig.tight_layout()
    fig.savefig(OUT / "crosstab_axial_codes.png", dpi=150)
    plt.close(fig)

    rng = np.random.default_rng(SEED)
    rows = []
    for c in codes:
        truth = has[c].values.astype(int)
        nmi = normalized_mutual_info_score(truth, facet)
        null = [normalized_mutual_info_score(rng.permutation(truth), facet) for _ in range(1000)]
        best = max((t for t in order if t != "mixed"), key=lambda t: share.loc[c, t])
        counts = crosstab.loc[c]
        rows.append({"axial_code": c, "n_items": int(truth.sum()), "NMI": nmi,
                     "ARI": adjusted_rand_score(truth, facet), "AMI": adjusted_mutual_info_score(truth, facet),
                     "null_NMI_mean": float(np.mean(null)),
                     "perm_p": (1 + sum(n >= nmi for n in null)) / 1001,
                     "purity_top_topic_share": float(counts.max() / counts.sum()), "top_topic": counts.idxmax(),
                     "most_enriched_topic": best, "enriched_rate": float(share.loc[c, best]),
                     "base_rate": float(truth.mean())})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "facet_scores.csv", index=False)

    first = df.axial_codes.map(lambda v: split_codes(v)[0])
    overall = {"first_listed_axial_code": {
        "NMI": normalized_mutual_info_score(first, facet), "ARI": adjusted_rand_score(first, facet),
        "AMI": adjusted_mutual_info_score(first, facet)}}
    (OUT / "facet_scores_overall.json").write_text(json.dumps(overall, indent=2))

    top_rows = []
    for t in range(probs.shape[1]):
        for rank, i in enumerate(probs[:, t].argsort()[::-1][:5], 1):
            top_rows.append({"topic_id": t, "topic_facet": ids[t], "rank": rank, "prob": probs[i, t], "item": names[i],
                             "axial_codes": df.axial_codes.iloc[i]})
    pd.DataFrame(top_rows).to_csv(OUT / "top_items_by_topic.csv", index=False)
    print(scores.round(3).to_string(index=False))
    print(overall)
    print(crosstab.to_string())


def stability(df, docs, dictionary, corpus):
    rows, assignments = [], []
    for seed in STABILITY_SEEDS:
        model = fit(corpus, dictionary, FINAL_K, seed)
        assignments.append(topic_matrix(model, corpus).argmax(1))
        rows.append({"seed": seed, "c_v": coherence(model, docs, dictionary)})
    for row, a in zip(rows, assignments):
        row["ARI_vs_seed_1"] = adjusted_rand_score(assignments[0], a)
    pairwise = [adjusted_rand_score(a, b) for a, b in combinations(assignments, 2)]
    pd.DataFrame(rows).to_csv(OUT / "stability.csv", index=False)
    axial = []
    rng = np.random.default_rng(SEED)
    for seed, a in zip(STABILITY_SEEDS, assignments):
        for c in sorted({c for v in df.axial_codes for c in split_codes(v)}):
            truth = df.axial_codes.map(lambda v: c in split_codes(v)).values.astype(int)
            nmi = normalized_mutual_info_score(truth, a)
            null = [normalized_mutual_info_score(rng.permutation(truth), a) for _ in range(500)]
            axial.append({"seed": seed, "axial_code": c, "NMI": nmi, "AMI": adjusted_mutual_info_score(truth, a),
                          "perm_p": (1 + sum(n >= nmi for n in null)) / 501})
    axial = pd.DataFrame(axial)
    axial.to_csv(OUT / "stability_axial.csv", index=False)
    print(axial.groupby("axial_code").agg(mean_AMI=("AMI", "mean"), seeds_p_below_05=("perm_p", lambda x: (x < .05).sum())).round(3).to_string())
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"mean pairwise ARI across seeds: {np.mean(pairwise):.3f}")
    return float(np.mean(pairwise))


def title_sensitivity(df, main_dom):
    docs = build_docs(df, use_titles=False)
    dictionary, corpus = build_corpus(docs)
    model = fit(corpus, dictionary, FINAL_K)
    result = {"vocab_size": len(dictionary), "c_v": coherence(model, docs, dictionary),
              "ARI_vs_main_run": adjusted_rand_score(main_dom, topic_matrix(model, corpus).argmax(1)),
              "topics": [[w for w, _ in model.show_topic(t, topn=10)] for t in range(FINAL_K)]}
    (OUT / "sensitivity_no_title_stopwords.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print({k: v for k, v in result.items() if k != "topics"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    for package in ("stopwords", "punkt", "punkt_tab"):
        nltk.download(package, quiet=True)

    df = pd.read_csv(ROOT / "collection.csv", encoding="utf-8-sig")
    print(df.dtypes.to_string())
    print(df.sample(3, random_state=SEED).to_string(max_colwidth=60))
    names = (df.artist + " - " + df.track.astype(str)).tolist()

    docs = build_docs(df)
    dictionary, corpus = build_corpus(docs)
    lengths = np.array([sum(n for _, n in bow) for bow in corpus])
    print(f"vocab={len(dictionary)} tokens/doc median={np.median(lengths)} min={lengths.min()} under20={(lengths < 20).sum()}")
    sweep(docs, dictionary, corpus, names)
    if args.sweep_only or FINAL_K is None:
        return

    model = fit(corpus, dictionary, FINAL_K)
    assert set(LABELS) == set(range(FINAL_K)), "LABELS must cover every topic"
    for t, (label, anchor) in LABELS.items():
        top = [w for w, _ in model.show_topic(t, topn=15)]
        assert anchor in top, f"topic {t} ({label}) lost its anchor word {anchor!r}: relabel before saving"
    probs = topic_matrix(model, corpus)
    dom, top_p = probs.argmax(1), probs.max(1)
    ids = {t: label for t, (label, _) in LABELS.items()}
    assigned = top_p >= THRESHOLD
    facet = np.array([ids[t] if a else "mixed" for t, a in zip(dom, assigned)])

    model.save(str(OUT / "lda_final.model"))
    dictionary.save(str(OUT / "dictionary.gensim"))
    topics = [{"topic_id": t, "top_words": [{"word": w, "weight": float(p)} for w, p in model.show_topic(t, topn=15)],
               "suggested_label": f"{ids[t]} (suggested)", "n_items": int(((dom == t) & assigned).sum())}
              for t in range(FINAL_K)]
    (OUT / "topics.json").write_text(json.dumps(topics, indent=2, ensure_ascii=False))
    doc_topics = pd.DataFrame({"item_id": df.index, "artist": df.artist, "track": df.track, "dominant_topic": dom,
                               "dominant_prob": top_p})
    for t in range(FINAL_K):
        doc_topics[f"topic_{t}"] = probs[:, t]
    doc_topics.to_csv(OUT / "doc_topics.csv", index=False)
    out = df.copy()
    out["topic_facet"] = facet
    out["topic_facet_id"] = [str(t) if a else "mixed" for t, a in zip(dom, assigned)]
    out.to_csv(OUT / "collection_with_topics.csv", index=False, encoding="utf-8-sig")

    order = [ids[t] for t in range(FINAL_K)] + (["mixed"] if not assigned.all() else [])
    compare_axial(df, pd.Series(facet), ids, probs, names, order)
    stability(df, docs, dictionary, corpus)
    title_sensitivity(df, dom)


if __name__ == "__main__":
    main()
