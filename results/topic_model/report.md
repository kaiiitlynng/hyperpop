# Topic model of the hyperpop lyrics vs. the axial codes

> **Superseded for coding v5:** this run compares against the v4 axial codes. See `results/clustering/report.md` for the v5 code clusters and the artist-context analysis.

**Summary.** LDA on the lyrics does not find stable clusters. At k=10, rerunning with another seed regroups the songs almost at random (mean pairwise ARI 0.028 over 10 seeds). The topics carry a small signal for three of the nine axial codes and little or none for the rest. I do not recommend shipping `topic_facet` in the browser as it stands.

## 1. Method

**Scope changes from the original task.** The subgenre, collective and record label facets do not exist in `collection.csv`, so the comparison uses `axial_codes` only, as instructed. The text is `lyrics` only. There is no last.fm text in the file, so the boilerplate list has no expected effect, and there are no multi-word tags to join. Label names could not be added to the stopwords because no label data exists. Output files use the real file name (`collection_with_topics.csv`).

**Preprocessing.** One document per song (300). Lowercase, remove LRC timestamps, tokenize with NLTK, keep tokens with at least one Latin letter (the notebook's rule). Stopwords: NLTK English, artist names and track titles. A one-word name is a stopword; a longer name is removed as a whole phrase. I added three things the task did not list: NLTK Spanish, German and French stopwords, contraction fragments, and sung filler ("yeah", "oh"). I also dropped one-character tokens. `filter_extremes(no_below=3, no_above=0.5, keep_n=None)` leaves 1,223 word types, a median of 85 tokens per song, and 11 songs with fewer than 20 tokens.

**Model.** gensim `LdaModel`, `alpha='auto'`, `passes=50`, `random_state=1`.

| k | c_v | Smallest topic | Largest topic |
| --- | --- | --- | --- |
| 4 | 0.386 | 56 | 102 |
| 6 | 0.390 | 37 | 69 |
| 8 | 0.380 | 26 | 52 |
| **10** | **0.411** | 18 | 53 |
| 12 | 0.395 | 14 | 37 |
| 15 | 0.383 | 9 | 43 |

**Choice of k.** I chose k=10 because it has the highest seed-1 coherence and no tiny topics (the smallest has 18 songs by dominant topic), and its lists separate romance, bravado and loneliness words somewhat better than k=4 to 8, where "love", "get", "fuck" and "time" recur throughout. The preference is weak. At k=10 alone, c_v runs from 0.371 to 0.421 across 10 seeds (`stability.csv`), which is wider than the whole spread across k, so coherence does not really pick a k here.

**Limitations.**
- Instability: see above. Topic ids and labels describe the seed-1 run only.
- `dominant_prob` is not confidence. It is near 1.00 for the top five items in every topic, yet the same songs move under another seed. The 0.3 cutoff therefore filters little: 8 songs are "mixed".
- Title stopwords remove ordinary words ("Cold", "Falling", "Mad"). Without title stopwords, coherence is similar (0.416) but the grouping is unrelated to the main run (ARI 0.007), in line with the seed instability (`sensitivity_no_title_stopwords.json`).
- Repeated choruses dominate some topics: "party" leads topic 4 through "party 4 u".
- Language: all three Théa songs (French) fall in topic 3; all three Rojuu songs and two of three Rakky Ripper songs (Spanish) fall in topic 1. All three CUPSIZE songs (Russian) are "mixed", because the Latin-letter rule removes Cyrillic. Japanese and Korean text is lost the same way.

## 2. Topics (seed 1, labels are suggested)

| id | Suggested label | Top words | Songs | Example items |
| --- | --- | --- | --- | --- |
| 0 | Pop life & keeping up | pop life back get keep real | 28 | Rebecca Black - Sugar Water Cyanide; 8485 - G.I.R.L. |
| 1 | Punches & promises | head promise want fuck punch wall | 25 | Rakky Ripper - ZIP; six impala - 6FINGERDEATHPUNCH |
| 2 | Night & time | go time night back take tell | 48 | Sueco - Sober/Hungover; That Kid - Dial Tone |
| 3 | Thinking & dancing (French-mixed) | think feel take time c'est tell | 23 | stxlkin - bleed; Chase Icon - Illegally Blonde |
| 4 | Party & profanity | fuck party shit need bitch think | 42 | Charli xcx - party 4 u; Cortisa Star - Fun |
| 5 | Loneliness & wanting | want make feel girl one better | 28 | Dorian Electra - Man to Man; NOT THE MAIN CHARACTERS - I Hate Every1 |
| 6 | Baby & crazy | baby go one crazy never feel | 18 | STYXVII - CHOKING!!!; Kid Trash - PALM ANGELS |
| 7 | Love & falling | love baby come make think fall | 39 | Jigitz - tell you straight; ADÉLA - Superscar |
| 8 | Begging & hating | get time eye love think stop | 21 | Tsu Nami - Obsessed; XTINA GG - ADDICTED 2 YOU |
| 9 | Kill & bitch bravado | keep feel kill bitch fuck stop | 20 | Alice Longyu Gao - LEGEND; Lieu - threat |

Songs counts exclude "mixed" (8). Full lists are in `topics.json` and `top_items_by_topic.csv`.

## 3. What the model surfaced that the axial codes had no slot for

- **Lyric language** is the clearest one. All three Théa songs are in topic 3 with "c'est" among its top words, and all three Rojuu songs are in topic 1. It is an attribute of the text, not a theme. It shows up by artist, and I did not test its stability across seeds.
- **Register (profanity and bravado).** Topic 4 (fuck, party, shit, bitch) and topic 9 (kill, bitch, fuck) are about register as much as subject. This overlaps Genre Trespassing (57% of topic 4 songs against a 28% base rate), so it is not a wholly new facet.
- **Mood, era, scene, platform:** I found no topic whose words support any of these. Topic 5 has "lonely" but its top items include SOPHIE - BIPP and Immaterial, which are not obviously about loneliness.

## 4. Where the axial codes impose structure the data doesn't support

Each code is a yes/no per song, because songs carry several codes. NMI and ARI compare it with `topic_facet`; AMI corrects for chance; p is a 1,000-run permutation test on seed 1 (`facet_scores.csv`). "Seeds" counts how many of 10 seeds give p < .05, using each song's dominant topic without the 0.3 cutoff (`stability_axial.csv`).

| Axial code | Songs | NMI | ARI | AMI | p | Seeds | Largest topic's share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Genre Trespassing | 84 | 0.037 | 0.014 | 0.025 | .002 | 10 | 29% |
| Love as Damage | 147 | 0.034 | 0.016 | 0.023 | .002 | 8 | 20% |
| Weaponized Excess | 85 | 0.029 | 0.011 | 0.017 | .002 | 6 | 19% |
| Music as Lover & Lifeline | 31 | 0.020 | 0.003 | 0.006 | .156 | 1 | 23% |
| Queer Self-Fashioning | 56 | 0.015 | -0.003 | 0.003 | .276 | 1 | 21% |
| Hedonic Coping | 78 | 0.014 | 0.001 | 0.002 | .271 | 1 | 21% |
| Citational Play | 83 | 0.011 | 0.003 | -0.001 | .539 | 0 | 19% |
| Self-Erasure | 98 | 0.011 | 0.000 | -0.001 | .475 | 2 | 22% |
| Screen-Mediated Selves | 56 | 0.010 | -0.001 | -0.003 | .669 | 1 | 16% |

- **Descriptive (some word-level signal):** Genre Trespassing, Love as Damage, Weaponized Excess. All three stay tiny (AMI 0.025 or less), and no topic is a stand-in for a code.
- **Curatorial (no recoverable signal here):** the other six have NMI close to the shuffled baseline (about 0.012 to 0.014). Every code is spread thinly: at most 29% of any code's songs fall in one topic.
- A near-zero score does not show a code is wrong. Codes such as Queer Self-Fashioning and Citational Play rest on reading and reference, which a bag-of-words model cannot see, and 300 short lyrics is little evidence.
- Taking the first-listed code as a single value gives NMI 0.094 but AMI 0.027. The NMI is mostly inflation from having many categories. I don't know that code order is meaningful, so treat this as a side check.

## 5. Recommendations

1. **Do not add `topic_facet` as a browser facet yet.** The groupings fail the stability test. If you want it for the assignment, label it experimental.
2. **Keep all nine axial codes.** Nothing here justifies merging, splitting or dropping one.
3. **Consider a language facet** taken directly from the lyrics. It is simpler and more reliable than a topic.
4. **If you try again:** model at artist level or with bios and tags if you can get them, try embeddings or NMF, or split lyrics by language first. Counting each repeated lyric line once did not help in a side check (four seeds, not saved to this folder).
5. **Caveat:** labels were written by Claude from top words and are suggestions.
