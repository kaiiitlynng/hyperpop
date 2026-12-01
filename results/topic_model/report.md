# Code-free topic model of the hyperpop lyrics, with artist LGBTQ+ context

**Summary.** The model groups the 300 songs using only two inputs: the lyrics and the artist's listed gender identity and sexual orientation. It does not read the codes or the codebook's context rules. Adding artist context changes little. The six lyric topics are nearly the same with and without it, and the songs still regroup heavily when the model is rerun with another seed (mean pairwise ARI 0.18 with context, 0.16 without). Topic membership is unrelated to whether an artist lists an LGBTQ+ identity (AMI 0.010, p = .45). Evaluated against the v5 codes afterwards, the topics carry a modest signal for Spectacle & Status, Genre Borrowing, Love as Damage and Weaponized Excess, and none for Queer Self-Fashioning.

Run: `python results/topic_model/run_topic_model.py` (about 2 minutes; needs `tomotopy`, `gensim`, `nltk`, `scikit-learn`).

## 1. What the model sees

| Input | Used to fit the model? |
| --- | --- |
| `lyrics` | Yes |
| `artist_gender_identity`, `artist_sexual_orientation` | Yes, grouped as trans/nonbinary (84 songs), LGB+ orientation only (60), none listed (156) |
| `artist`, `track` | Only to remove names and titles from the lyrics (as before) |
| initial, focused and axial codes; the codebook's context rules | **No.** The script reads only the five columns above. The v5 axial codes are loaded after every model is fit, for evaluation only. |

## 2. Method

**Text processing is unchanged from the original run:** NLTK tokens, English/Spanish/German/French stopwords, artist names and track titles removed, sung filler removed, words in at least 3 and at most 50% of songs. That leaves 1,223 word types. Four songs have no words left and are marked `no usable text`: the three CUPSIZE songs (Cyrillic script) and A. G. Cook's "Britpop" (only its title, repeated).

**Model: Dirichlet-multinomial regression (DMR).** This is LDA with document metadata (Mimno & McCallum 2008). Topics are still word distributions learned from the lyrics. The artist's context group sets a different prior on how common each topic is in that group's songs. A song's topic mix therefore still comes from its own words, but where its words are ambiguous, the artist's group adjusts the prior. This is the standard way to let a descriptor inform a topic model without making it a word in the text.

- Settings: tomotopy `DMRModel`, k = 6, α = 0.1, η = 0.01, σ = 1, 1,000 Gibbs iterations, 100 burn-in, seed 1, a single worker so runs are reproducible.
- **Baseline:** the same sampler and settings without the artist context (plain LDA), so any difference between the two comes from the context alone.
- **Engine change:** the original run used gensim's variational LDA. That model is replaced, so its numbers (ARI 0.028 at k = 10) are not directly comparable. The baseline here is the fair comparison.

**Choice of k = 6** (`k_sweep.csv`, 5 seeds per k). k = 6 is the DMR's most stable k (pairwise ARI 0.22 in the sweep), with topics of 19–78 songs and 93% of songs assigned. Coherence (c_v) varies only between 0.37 and 0.43 across all k, and runs at k = 6 range from 0.38 to 0.43 across seeds, so coherence does not pick a k.

**Significance tests shuffle whole artists.** Every artist has exactly 3 songs, and those songs share their artist's identity and style. The permutation tests therefore move each artist's three songs together, instead of treating the 300 songs as independent.

## 3. Topics (DMR, seed 1, labels are suggested)

| Topic | Songs | Top words | Example songs |
| --- | --- | --- | --- |
| Partying, wishing & the world | 76 | never party feel one better way could world | kmoe - it gets lonely; Ninajirachi - Fuck My Computer |
| Bravado & profanity | 57 | fuck think shit bitch get everybody bitches | recovery girl - IM UPSET; Slayyyter - $T. LOSER |
| Love & desire | 55 | make love baby go come fucking feel want | Alice Longyu Gao - Lesbians <3; Danny L Harle - On A Mountain |
| Time, night & hating | 44 | time take want go tell hate night every | six impala - 6FINGERDEATHPUNCH; Petal Supply - I Like You a Lot |
| Speed, blood & falling | 28 | need stop pop head back pretty fall blood | Rebecca Black - Sugar Water Cyanide; saraunh0ly - wutiwant |
| Promises & begging (multilingual) | 19 | keep promise eye see bad begging c'est quiero | Tsu Nami - eye2eye; Théa - ALLO?C MOI |

17 songs are `mixed` (no topic reaches 0.3) and 4 have `no usable text`. Full word lists are in `topics.json` and example songs in `top_items_by_topic.csv`.

## 4. What the artist context does

**Prior weight by group** (`context_effects.csv`; log scale, higher means more common in that group a priori):

| Topic | None listed | Trans/nonbinary | LGB+ only |
| --- | --- | --- | --- |
| Bravado & profanity | −0.95 | −0.61 | −0.59 |
| Time, night & hating | −0.62 | **−0.33** | −0.55 |
| Partying, wishing & the world | −0.34 | −0.34 | **−0.09** |
| Love & desire | −0.36 | −0.36 | −0.25 |
| Speed, blood & falling | −0.87 | −0.75 | −0.76 |
| Promises & begging (multilingual) | −2.07 | −2.78 | −1.69 |

- The model leans **Bravado & profanity** toward LGBTQ+ artists, **Time, night & hating** toward trans/nonbinary artists, and **Partying, wishing** toward LGB+ artists. The differences are about 1.3–1.4× in prior weight. That is small, and none of them shows up as a reliable split in the songs.
- **Outcome:** topic membership against artist context gives AMI 0.010, p = .45 with whole artists shuffled. The plain-LDA baseline gives 0.005, p = .61. Songs by LGBTQ+ artists spread across every topic. Lyric vocabulary alone does not separate them, and the context nudges the prior without creating identity-based topics.
- **Effect on the groupings:** DMR and plain LDA agree with ARI 0.60 at seed 1. The context moves some songs between topics but leaves the overall structure intact. Stability barely changes: 0.18 with context, 0.16 without, over 10 seeds.
- **Artist style:** two songs by the same artist share a topic 34% of the time, against 17% by chance (p = .001). For plain LDA it is 28%. Part of what the topics capture is how individual artists write, and the artist-level context strengthens that a little.

## 5. Evaluation against the v5 codes (after fitting; `facet_scores.csv`)

| Axial code | Songs | AMI | p (artist blocks) | Most enriched topic (rate vs base) |
| --- | --- | --- | --- | --- |
| Genre Borrowing | 48 | 0.061 | .001 | Bravado & profanity (46% vs 16%) |
| Spectacle & Status | 80 | 0.059 | .001 | Bravado & profanity (63% vs 27%) |
| Love as Damage | 143 | 0.030 | .001 | Promises & begging (68% vs 48%) |
| Weaponized Excess | 78 | 0.022 | .003 | Bravado & profanity (42% vs 26%) |
| Citational Play | 82 | 0.007 | .13 | – |
| Self-Erasure | 99 | 0.005 | .19 | – |
| Music as Lifeline | 27 | 0.005 | .22 | – |
| Screen-Mediated Selves | 43 | 0.003 | .28 | – |
| Queer Self-Fashioning | 58 | −0.002 | .62 | – |
| Hedonic Coping | 78 | −0.002 | .72 | – |

- **Signal in the lyrics:** the Bravado topic picks up the flexing, rap-borrowing and threatening themes together. Love as Damage has a weak word-level footprint.
- **No signal:** Queer Self-Fashioning, Hedonic Coping, Screen-Mediated Selves, Music as Lifeline, Self-Erasure and Citational Play. These codes rest on reading, reference and context that a bag-of-words model can't see. A near-zero score doesn't show a code is wrong.
- **Baseline LDA** (`baseline_lda_facet_scores.csv`) gives nearly the same pattern; its mean AMI across codes is within 0.003 of the DMR's. Adding artist context neither helps nor hurts the match to the codes.

## 6. Limitations

- **Instability:** at ARI 0.18, many songs change topic when the seed changes. Topic ids and labels describe the seed-1 run only.
- **Identity data** covers only what artists list publicly. "None listed" doesn't mean not LGBTQ+, so the context variable undercounts.
- **Context is artist-level:** all three songs by an artist share the same value, which is why tests shuffle whole artists.
- **Language:** Cyrillic, Japanese and Korean text is lost. French and Spanish words cluster into the multilingual topic.
- **Labels** were written by Claude from top words and are suggestions.

## 7. Recommendations

1. **Don't ship the topic facet as a primary browser facet.** It is still unstable. If you need it for the assignment, label it experimental.
2. **Report artist context as a descriptor rather than a grouping.** In this collection, the lyrics of LGBTQ+ artists aren't distinguishable from the rest on vocabulary. That supports your codebook's approach, which brings identity in through interpretation (the context rules) rather than through word counts.
3. **If you try again without codes:** use multilingual sentence embeddings, which handle every script and capture meaning beyond single words, and keep artist context as a post-hoc test or DMR prior as here.
