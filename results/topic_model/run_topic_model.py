"""Code-free topic model of the hyperpop lyrics, with the artist's listed LGBTQ+ context.

python results/topic_model/run_topic_model.py [--sweep-only]

The model sees only each song's lyrics and its artist's listed gender identity and sexual
orientation. It never reads the initial, focused or axial codes, or the codebook's context
rules. The v5 axial codes are loaded after the model is fit, only to evaluate it.

Model: Dirichlet-multinomial regression (DMR; Mimno & McCallum 2008). The topics are learned
from the lyrics, as in LDA; the artist's context group shifts the prior on how common each
topic is in that group's songs. The same Gibbs sampler without the context (plain LDA) is
run alongside as the baseline, so differences between the two come from the context alone.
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
import tomotopy as tp
from gensim import corpora
from gensim.models import CoherenceModel
from nltk.corpus import stopwords
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MODEL_COLUMNS = ["artist", "track", "lyrics", "artist_gender_identity", "artist_sexual_orientation"]
SEED = 1
K_VALUES = [4, 6, 8, 10, 12, 15]
ITERATIONS, BURN_IN = 1000, 100
ALPHA, ETA, SIGMA = 0.1, 0.01, 1.0
NO_BELOW, NO_ABOVE = 3, 0.5
THRESHOLD = 0.3
NO_TEXT = "no usable text"
SWEEP_SEEDS = range(1, 6)
STABILITY_SEEDS = range(1, 11)
PERMUTATIONS = 1000

# Set after reading the sweep. Keys are topic ids at FINAL_K with SEED.
FINAL_K = 6
# topic id: (suggested label, word that must stay in the topic's top 15)
LABELS = {
    0: ("Speed, blood & falling", "blood"),
    1: ("Bravado & profanity", "bitch"),
    2: ("Love & desire", "love"),
    3: ("Partying, wishing & the world", "world"),
    4: ("Promises & begging (multilingual)", "c'est"),
    5: ("Time, night & hating", "night"),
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
    """Same vocabulary filter as before; returns each song's tokens restricted to the kept vocabulary."""
    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)
    kept = [[t for t in d if t in dictionary.token2id] for d in docs]
    return dictionary, kept


def artist_context(df):
    """The artist's listed identity, grouped. Taken from the two descriptor columns only."""
    groups = []
    for gender, orientation in zip(df.artist_gender_identity, df.artist_sexual_orientation):
        gender = gender if isinstance(gender, str) else ""
        if "trans" in gender or "nonbinary" in gender:
            groups.append("trans/nonbinary")
        elif isinstance(orientation, str) and orientation.strip():
            groups.append("LGB+ (orientation only)")
        else:
            groups.append("none listed")
    return np.array(groups)


def fit(tokens, k, seed=SEED, context=None):
    """DMR when context is given, otherwise LDA, with the same sampler and settings.
    Songs with no tokens left are not added; topic_matrix gives them NaN rows."""
    if context is None:
        model = tp.LDAModel(k=k, alpha=ALPHA, eta=ETA, seed=seed)
        for words in tokens:
            if words:
                model.add_doc(words)
    else:
        model = tp.DMRModel(k=k, alpha=ALPHA, eta=ETA, sigma=SIGMA, seed=seed)
        for words, group in zip(tokens, context):
            if words:
                model.add_doc(words, metadata=group)
    model.usable = np.array([bool(w) for w in tokens])
    model.burn_in = BURN_IN
    model.train(ITERATIONS, workers=1)
    return model


def topic_matrix(model):
    out = np.full((len(model.usable), model.k), np.nan)
    out[model.usable] = [doc.get_topic_dist() for doc in model.docs]
    return out


def dominant(probs):
    """Dominant topic id per song, -1 for a song with no usable text."""
    return np.where(np.isnan(probs).any(1), -1, np.nan_to_num(probs, nan=-1).argmax(1))


def facet_labels(probs, ids):
    dom, top = dominant(probs), np.nan_to_num(probs, nan=0).max(1)
    return np.array([NO_TEXT if d < 0 else ids[d] if p >= THRESHOLD else "mixed" for d, p in zip(dom, top)])


def top_words(model, t, n=10):
    return [w for w, _ in model.get_topic_words(t, top_n=n)]


def coherence(model, tokens, dictionary):
    topics = [top_words(model, t) for t in range(model.k)]
    return CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary, coherence="c_v", processes=1).get_coherence()


def mean_pairwise_ari(assignments):
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(assignments, 2)]))


def sweep(tokens, dictionary, context, names):
    rows = []
    for k in K_VALUES:
        for variant, ctx in (("DMR (artist context)", context), ("LDA (lyrics only)", None)):
            runs = [fit(tokens, k, s, ctx) for s in SWEEP_SEEDS]
            model, probs = runs[0], topic_matrix(runs[0])
            dom, top = dominant(probs), np.nan_to_num(probs, nan=0).max(1)
            sizes = np.bincount(dom[dom >= 0], minlength=k)
            rows.append({"k": k, "model": variant, "c_v": coherence(model, tokens, dictionary),
                         "seed_pairwise_ARI": mean_pairwise_ari([dominant(topic_matrix(m)) for m in runs]),
                         "share_assigned": float((top >= THRESHOLD).mean()),
                         "smallest_topic": int(sizes.min()), "largest_topic": int(sizes.max())})
            print(f"\n=== {variant} k={k} c_v={rows[-1]['c_v']:.3f} ARI={rows[-1]['seed_pairwise_ARI']:.3f}")
            if ctx is not None:
                for t in range(k):
                    print(f"topic {t} (n={sizes[t]}): " + " ".join(top_words(model, t)))
                    for i in np.nan_to_num(probs[:, t], nan=-1).argsort()[::-1][:3]:
                        print(f"      {probs[i, t]:.2f} {names[i]}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "k_sweep.csv", index=False)
    print("\n" + table.round(3).to_string(index=False))


def block_permutations(labels, artists, n=PERMUTATIONS):
    """Shuffle labels by artist block: each artist's songs move together, keeping within-artist clumping."""
    rng = np.random.default_rng(SEED)
    blocks = [np.flatnonzero(artists == a) for a in pd.unique(artists)]
    sizes = {len(b) for b in blocks}
    assert len(sizes) == 1, "block permutation needs the same number of songs per artist"
    for _ in range(n):
        order = rng.permutation(len(blocks))
        out = np.empty_like(labels)
        for target, source in zip(blocks, order):
            out[target] = labels[blocks[source]]
        yield out


def score(truth, facet, artists):
    ami = adjusted_mutual_info_score(truth, facet)
    null = [adjusted_mutual_info_score(truth, p) for p in block_permutations(facet, artists)]
    return ami, (1 + sum(n >= ami for n in null)) / (PERMUTATIONS + 1)


def artist_clumping(facet, artists):
    """Share of same-artist song pairs that share a topic, against artist-blind shuffles."""
    def same(lab):
        hits = pairs = 0
        for a in pd.unique(artists):
            values = lab[artists == a]
            pairs += len(values) * (len(values) - 1) // 2
            hits += sum(int(x == y) for x, y in combinations(values, 2))
        return hits / pairs
    observed = same(facet)
    rng = np.random.default_rng(SEED)
    null = [same(rng.permutation(facet)) for _ in range(PERMUTATIONS)]
    return {"same_artist_same_topic": observed, "chance": float(np.mean(null)),
            "perm_p": (1 + sum(n >= observed for n in null)) / (PERMUTATIONS + 1)}


def load_axial_codes_for_evaluation(df):
    """Read only after the model is fit. Returns one row per song, one boolean column per v5 axial code."""
    coded = pd.read_csv(ROOT / "collection.csv", encoding="utf-8-sig", usecols=["artist", "track", "focused_code_keys"])
    assert (coded.artist.values == df.artist.values).all() and (coded.track.astype(str).values == df.track.astype(str).values).all()
    book = pd.read_csv(ROOT / "coding/codebook_v5.csv", encoding="utf-8-sig").set_index("code")
    axial = coded.focused_code_keys.str.split().map(lambda fs: {book.rolls_up_to[f] for f in fs})
    codes = list(book[book.level == "axial"].index)
    return pd.DataFrame({c: axial.map(lambda a: c in a) for c in codes})


def evaluate(df, facet, order, context, has, artists, prefix):
    crosstab = pd.DataFrame({t: has[(facet == t)].sum() for t in order})
    crosstab.index.name = "axial_code"
    crosstab.loc["Artist: trans/nonbinary"] = [int(((facet == t) & (context == "trans/nonbinary")).sum()) for t in order]
    crosstab.loc["Artist: LGB+ (orientation only)"] = [int(((facet == t) & (context == "LGB+ (orientation only)")).sum())
                                                       for t in order]
    crosstab.to_csv(OUT / f"{prefix}crosstab.csv")

    rows = []
    for c in has.columns:
        truth = has[c].values.astype(int)
        ami, p = score(truth, facet, artists)
        share = pd.Series(truth).groupby(facet).mean()
        best = share.drop(["mixed", NO_TEXT], errors="ignore").idxmax()
        counts = pd.Series(truth).groupby(facet).sum()
        rows.append({"target": c, "n_songs": int(truth.sum()), "NMI": normalized_mutual_info_score(truth, facet),
                     "AMI": ami, "perm_p_artist_blocks": p, "most_enriched_topic": best,
                     "enriched_rate": float(share[best]), "base_rate": float(truth.mean()),
                     "share_in_one_topic": float(counts.max() / max(1, counts.sum()))})
    ami, p = score(context, facet, artists)
    lgbtq = (context != "none listed").astype(int)
    share = pd.Series(lgbtq).groupby(facet).mean()
    best = share.drop(["mixed", NO_TEXT], errors="ignore").idxmax()
    rows.append({"target": "artist lists LGBTQ+ (3 groups)", "n_songs": int(lgbtq.sum()),
                 "NMI": normalized_mutual_info_score(context, facet), "AMI": ami, "perm_p_artist_blocks": p,
                 "most_enriched_topic": best, "enriched_rate": float(share[best]), "base_rate": float(lgbtq.mean()),
                 "share_in_one_topic": float(pd.Series(lgbtq).groupby(facet).sum().max() / lgbtq.sum())})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / f"{prefix}facet_scores.csv", index=False)
    return scores, crosstab


def heatmap(crosstab, facet, order, path):
    share = crosstab / [max(1, int((facet == t).sum())) for t in order]
    fig, ax = plt.subplots(figsize=(1.5 * len(order) + 6, 8))
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.axhline(len(share) - 2.5, color="black", lw=1.5)
    ax.set_xticks(range(len(order)), [f"{t}\n(n={int((facet == t).sum())})" for t in order], rotation=35, ha="right")
    ax.set_yticks(range(len(share)), list(share.index))
    for y in range(len(share)):
        for x in range(len(order)):
            v = share.values[y, x]
            ax.text(x, y, f"{crosstab.values[y, x]}\n{v:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else "black")
    ax.set_title("Lyrics + artist-context topics (DMR): v5 axial codes and artist context per topic\n"
                 "(codes were not used to fit the model)")
    fig.colorbar(im, label="share of topic's songs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    for package in ("stopwords", "punkt", "punkt_tab"):
        nltk.download(package, quiet=True)

    df = pd.read_csv(ROOT / "collection.csv", encoding="utf-8-sig", usecols=MODEL_COLUMNS)
    names = (df.artist + " - " + df.track.astype(str)).tolist()
    artists = df.artist.values
    context = artist_context(df)
    print(pd.Series(context).value_counts().to_string())

    tokens = build_docs(df)
    dictionary, tokens = build_corpus(tokens)
    lengths = np.array([len(t) for t in tokens])
    print("no tokens left:", [names[i] for i in np.flatnonzero(lengths == 0)])
    print(f"vocab={len(dictionary)} tokens/doc median={np.median(lengths)} min={lengths.min()} under20={(lengths < 20).sum()}")
    sweep(tokens, dictionary, context, names)
    if args.sweep_only or FINAL_K is None:
        return

    model = fit(tokens, FINAL_K, context=context)
    assert set(LABELS) == set(range(FINAL_K)), "LABELS must cover every topic"
    for t, (label, anchor) in LABELS.items():
        assert anchor in top_words(model, t, 15), f"topic {t} ({label}) lost its anchor word {anchor!r}: relabel"
    probs = topic_matrix(model)
    dom, top_p = dominant(probs), np.nan_to_num(probs, nan=0).max(1)
    ids = {t: label for t, (label, _) in LABELS.items()}
    assigned = (top_p >= THRESHOLD) & (dom >= 0)
    facet = facet_labels(probs, ids)
    order = [ids[t] for t in range(FINAL_K)] + [x for x in ("mixed", NO_TEXT) if x in set(facet)]

    model.save(str(OUT / "dmr_final.bin"))
    dictionary.save(str(OUT / "dictionary.gensim"))
    groups = list(model.metadata_dict)
    lambdas = np.array(model.lambdas)  # k x groups: log prior weight of each topic in each group
    effects = pd.DataFrame(lambdas, columns=groups, index=[ids[t] for t in range(FINAL_K)])
    effects.index.name = "topic"
    effects.to_csv(OUT / "context_effects.csv")
    topics = [{"topic_id": t, "suggested_label": f"{ids[t]} (suggested)",
               "top_words": [{"word": w, "weight": float(p)} for w, p in model.get_topic_words(t, top_n=15)],
               "n_items": int(((dom == t) & assigned).sum()),
               "prior_weight_by_artist_context": {g: round(float(effects.loc[ids[t], g]), 3) for g in groups}}
              for t in range(FINAL_K)]
    (OUT / "topics.json").write_text(json.dumps(topics, indent=2, ensure_ascii=False))
    doc_topics = pd.DataFrame({"item_id": df.index, "artist": df.artist, "track": df.track,
                               "artist_context": context, "dominant_topic": dom, "dominant_prob": top_p})
    for t in range(FINAL_K):
        doc_topics[f"topic_{t}"] = probs[:, t]
    doc_topics.to_csv(OUT / "doc_topics.csv", index=False)
    out = df.copy()
    out["artist_context"] = context
    out["topic_facet"] = facet
    out["topic_facet_id"] = [str(t) if a else f for t, a, f in zip(dom, assigned, facet)]
    out.to_csv(OUT / "collection_with_topics.csv", index=False, encoding="utf-8-sig")
    top_rows = [{"topic_id": t, "topic_facet": ids[t], "rank": r, "prob": probs[i, t], "item": names[i],
                 "artist_context": context[i]}
                for t in range(FINAL_K) for r, i in enumerate(np.nan_to_num(probs[:, t], nan=-1).argsort()[::-1][:5], 1)]
    pd.DataFrame(top_rows).to_csv(OUT / "top_items_by_topic.csv", index=False)

    # Stability, for the DMR and the lyrics-only baseline.
    stability = {}
    for variant, ctx in (("DMR (artist context)", context), ("LDA (lyrics only)", None)):
        runs = [fit(tokens, FINAL_K, s, ctx) for s in STABILITY_SEEDS]
        assignments = [dominant(topic_matrix(m)) for m in runs]
        stability[variant] = {"seed_pairwise_ARI": mean_pairwise_ari(assignments),
                              "c_v_by_seed": [round(coherence(m, tokens, dictionary), 4) for m in runs]}
        if ctx is None:
            baseline, baseline_dom = runs[0], assignments[0]
    stability["ARI_DMR_vs_LDA_seed_1"] = adjusted_rand_score(dom, baseline_dom)
    (OUT / "stability.json").write_text(json.dumps(stability, indent=2))

    # Evaluation only: the codes are read here, after every model is fit.
    has = load_axial_codes_for_evaluation(df)
    scores, crosstab = evaluate(df, facet, order, context, has, artists, "")
    heatmap(crosstab, facet, order, OUT / "crosstab_axial_codes.png")
    base_facet = facet_labels(topic_matrix(baseline), {t: str(t) for t in range(FINAL_K)})
    base_order = sorted(set(base_facet))
    base_scores, _ = evaluate(df, base_facet, base_order, context, has, artists, "baseline_lda_")
    clumping = {"DMR (artist context)": artist_clumping(facet, artists),
                "LDA (lyrics only)": artist_clumping(base_facet, artists)}
    summary = {"final_k": FINAL_K, "vocab": len(dictionary), "stability": stability, "artist_clumping": clumping,
               "mean_axial_AMI": {"DMR": float(scores.AMI[:-1].mean()), "LDA": float(base_scores.AMI[:-1].mean())},
               "artist_context_AMI": {"DMR": float(scores.AMI.iloc[-1]), "LDA": float(base_scores.AMI.iloc[-1])}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    print(effects.round(2).to_string())
    print(scores.round(3).to_string(index=False))
    print(base_scores.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
