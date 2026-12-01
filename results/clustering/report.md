# Clustering the coded collection (coding v5), with artist LGBTQ+ context

**Summary.** I clustered the 300 songs on their v5 initial codes instead of their lyrics. These clusters are far more stable than the lyrics topics: rerunning with another seed gives a mean pairwise ARI of 0.42, compared with 0.028 for LDA. They recover four themes well: Self-Erasure, Citational Play, Love as Damage and Spectacle & Status. They do not form a Queer Self-Fashioning cluster. They are unrelated to whether the artist lists an LGBTQ+ identity (AMI 0.006, p = .20). Applying the codebook's context rules does change the clusters (ARI 0.75 with versus without them), and it moves most context-rule songs into one mixed cluster. Adding the artist's identity directly as a feature makes the clusters sort artists by identity instead of songs by theme, so I left it out of the main run.

Run: `python results/clustering/run_clustering.py` (about 1 minute). The inputs are `collection.csv`, rebuilt by `build_collection.py` from `coding/coding_v5.csv` and `coding/codebook_v5.csv`.

## 1. What changed from v4

- **Codes:** the v5 sheet has 56 initial, 18 focused and 10 axial codes. Spectacle & Status is a new axial code. Genre Trespassing is now Genre Borrowing, and Music as Lover & Lifeline is now Music as Lifeline. `build_collection.py` checks that every song's initial codes roll up to its focused codes and its focused codes to its axial codes. All 300 songs pass.
- **Artist context:** 48 artists (144 songs) list a gender identity or sexual orientation. `lgbtq_context` groups them as trans/nonbinary (84 songs), LGB+ orientation only (60) and none listed (156). The codebook's context rules let 10 ambiguous initial codes (e.g. `desiring_a_boy`, `modifying_body`, `adopting_persona`) also count toward Queer Desire & Gender Play (QD). Four of those rules apply only to trans or nonbinary artists. I recomputed the rules, and they match the coders' sheet on every song. **21 songs** get QD only through artist context. `queer_reading` now records which codes and which identity triggered it.

## 2. Method

- **Features:** each song is a binary vector of its 56 initial codes, plus one feature, `QD (artist context)`, when a context rule fires. That applies artist identity the way the codebook does: it changes how a code is read, and it is not a property of the song by itself. Features are IDF-weighted and L2-normalized.
- **Algorithm:** k-means on the normalized vectors (cosine k-means) with 50 initializations, seed 1.
- **Choice of k = 10** (`k_sweep.csv`): stability is a local peak at k = 10 (bootstrap ARI 0.43 on 80% subsamples), cluster sizes run from 13 to 68, and it matches the number of axial codes. k = 6 is more stable (0.57) but puts 122 songs in one cluster. Silhouette is low at every k (0.14–0.21). Songs carry several codes each, so the clusters overlap rather than separate cleanly.
- **Labels:** each label is the cluster's one or two most common focused codes. I relabeled clusters 2 and 5 by hand, because their top codes describe them poorly. The script checks those labels against the data before it saves.

**Why this is partly circular:** the axial codes are built from the same initial codes, so agreement with them is expected. The useful test is which themes form a cluster of their own and which spread across many clusters.

## 3. Clusters

| Cluster | Songs | Defining codes (share of songs) | Artist lists LGBTQ+ |
| --- | --- | --- | --- |
| Partying & everything else (residual) | 68 | Partying 50%, Threats 24%, Sex 24% | 46% |
| Music, queer play & scene nostalgia (mixed) | 38 | Music 42%, Queer desire 34%, Nostalgia 34%, Scene shout-outs 34% | 66% |
| Flexing + Genre borrowing | 35 | Flexing 94%, Genre borrowing 63% | 34% |
| Self-Destructing & Self-Loathing | 34 | Self-destructing 100% | 53% |
| Citing Pop & Internet Culture | 33 | Pop culture 100%, Flexing 36% | 64% |
| Being Left + Pining | 22 | Being left 59%, Pining 55% | 55% |
| Dissociating & Escaping into Dreams | 22 | Dissociating 100%, Pining 36% | 32% |
| Being Left + Partying | 21 | Being left 100%, Partying 48% | 38% |
| Surrendering & Seizing Control | 14 | Control 100% | 36% |
| Pining, Waiting & Pleading | 13 | Pining 100%, Control 31% | 38% |

Base rate for "artist lists LGBTQ+": 48%. Full profiles and example songs are in `clusters.json`, song assignments in `collection_with_clusters.csv`, and the heatmap is `clusters_by_axial_and_context.png`.

## 4. Clusters against the axial codes (`main_axial_scores.csv`)

| Axial code | Songs | AMI | p | Most of it in one cluster |
| --- | --- | --- | --- | --- |
| Self-Erasure | 99 | 0.182 | .001 | 34% |
| Citational Play | 82 | 0.177 | .001 | 40% |
| Love as Damage | 143 | 0.155 | .001 | 20% |
| Spectacle & Status | 80 | 0.136 | .001 | 41% |
| Genre Borrowing | 48 | 0.084 | .001 | 46% |
| Music as Lifeline | 27 | 0.053 | .001 | 59% |
| Hedonic Coping | 78 | 0.049 | .001 | 44% |
| Queer Self-Fashioning | 58 | 0.030 | .001 | 29% |
| Weaponized Excess | 78 | 0.021 | .004 | 36% |
| Screen-Mediated Selves | 43 | 0.000 | .41 | 26% |

- **Themes that form clusters:** Self-Erasure, Citational Play, Love as Damage and Spectacle & Status each have at least one cluster where every song, or nearly every song, carries the code. Love as Damage splits into three clusters (being left, pining, control), which follows its three focused codes.
- **Themes that run across clusters:** Queer Self-Fashioning, Weaponized Excess and Screen-Mediated Selves rarely make up a song's main content. They appear alongside other themes. Screen-Mediated Selves has no relation to the clusters at all. These codes work better as filters (tags) than as clusters.

## 5. Artist LGBTQ+ context

**Cluster membership and artist identity are unrelated** (AMI 0.006, perm p = .20; χ² p = .17). Songs by LGBTQ+ artists are spread across every cluster. Two clusters lean that way: the mixed music/queer/nostalgia cluster (66% against a 48% base rate) and Citing Pop & Internet Culture (64%).

**The context rule matters for the songs it touches** (`summary.json` → `ablation`):

| Run | ARI vs main | ARI on the 25 context-rule songs | Identity vs clusters (Cramér's V) | Mean axial AMI |
| --- | --- | --- | --- | --- |
| Main: context rules applied | – | – | 0.20 (n.s.) | 0.089 |
| No context rules | 0.75 | 0.53 | 0.18 (n.s.) | 0.089 |
| Identity added as a feature | 0.32 | 0.17 | **0.68** | 0.065 |

- With the rules applied, 11 of the 25 context-rule songs move into the mixed music/queer/nostalgia cluster, next to songs coded directly for queer desire and gender play (`context_rule_songs.csv`). Without the rules, that cluster absorbs a different set of songs and grows to 66. So the rule does what the codebook intends: it places ambiguous lyrics by queer and trans artists near explicitly queer lyrics.
- **Adding identity as a feature is the wrong design.** It produces a 100%-LGBTQ+ cluster and a 7%-LGBTQ+ cluster, so it groups artists rather than song themes, and it lowers agreement with every axial code. It is reported here as a sensitivity check only.
- **Code co-occurrence** (`code_clusters.csv`): I grouped initial codes by how often they share a song, and split each context-rule code by whether the artist context applied. The context uses sit near direct queer codes: `modifying_body [artist context]` is nearest to `playing_with_gender`, `questioning_identity [artist context]` has `declaring_queerness` among its three nearest, and the context codes sit near each other. Each has only 3–8 songs, so treat this as suggestive. Across all codes, co-occurrence weakly matches the focused roll-ups (AMI 0.10, p = .011) and does not match the axial roll-ups (AMI 0.05, p = .11). Codes that share a focused code are not much more likely to share a song. That is expected, since alternatives like `being_left` and `being_betrayed` seldom occur together.

## 6. Lyrics LDA against v5 (`lda_vs_v5.csv`)

The earlier lyrics topics (`results/topic_model`, unchanged) remain weak against the v5 codes. The highest is AMI 0.029, for Genre Borrowing and Spectacle & Status. They show no relation to artist identity (AMI −0.007, p = .86). Lyric vocabulary alone does not separate songs by LGBTQ+ artists from the rest. The queer reading depends on the context that the coding process adds.

## 7. Recommendations

1. **Use `code_cluster` as the browser's grouping facet** if you want one. It is about 15 times more stable than the topic facet, and every cluster has a readable code profile. Label cluster 2 as a residual group.
2. **Keep Queer Self-Fashioning, Weaponized Excess and Screen-Mediated Selves as filters, not clusters.** They run across clusters by nature.
3. **Keep the context rules,** and show artist identity as metadata (the `queer_reading` text on each song page) rather than as a clustering input.
4. **If you want a cluster that holds queer songs together,** a facet built from `QD` plus `context_qd_codes` would do that directly. No clustering method used here produces one.
5. **Caveats:** there are 300 songs and an average of about 4 codes per song. Labels are suggested by Claude from code shares. Identity data covers only what artists list publicly, so "none listed" doesn't mean not LGBTQ+.
