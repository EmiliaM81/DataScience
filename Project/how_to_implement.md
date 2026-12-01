# CLINC150 project: how to do it in a month

Goal: one notebook + a short report. Not a production assistant, just methods from the lectures (TF-IDF, embeddings, PCA/t-SNE, clustering, outliers, classification, OOS).

Data: `data_full.json` + `domains.json` from https://github.com/clinc/oos-eval/tree/master/data

Slides that help most:
- L2: cosine, plots, data types
- L3: leakage (fit only on train), outliers (distance / density / Isolation Forest)
- L4: PCA, t-SNE (no out-of-sample)
- L5/L6: K-Means, hierarchical, DBSCAN, silhouette, ARI/NMI, classifiers, train/val/test
- L7: TF-IDF, text preprocessing, embeddings

Rules for the whole month:
1. `SEED = 42` everywhere.
2. Fit TF-IDF / PCA / SVD / scaling on train. Val and test only transform.
3. Thresholds and hyperparameters on validation. Test once, at the end.
4. t-SNE is for plots only, not a feature for models.
5. Do not use `oos_train` to fit detectors. Fit on in-scope train.

Suggested subset (24 intents, 6 domains, 4 each):
- banking: `balance`, `transfer`, `pay_bill`, `bill_due`
- credit_cards: `credit_limit`, `credit_limit_change`, `report_lost_card`, `card_declined`
- travel: `book_flight`, `flight_status`, `book_hotel`, `lost_luggage`
- kitchen_and_dining: `restaurant_reservation`, `cancel_reservation`, `recipe`, `calories`
- home: `reminder`, `reminder_update`, `todo_list`, `todo_list_update`
- auto_and_commute: `oil_change_when`, `oil_change_how`, `directions`, `traffic`

Why this: each domain has a confusing pair. With `oil_change_when` / `oil_change_how` you can see why dumping stopwords is a bad idea (when/how). You can pick other 20-30 intents, as long as you take at least 4 domains and the same intents in all splits.

Pace: ~4-6h / week. If you have less time, do the "must" items. The rest is "nice".

## Report as you go

Do not leave the report for the last night. Keep `report/report.md` open from week 1 and paste short bits after each section.

Rough report skeleton (fill section by section):

1. Intro: what the project is, what you try to do
2. Data and preprocessing (3.1)
3. Representations (3.2)
4. Dimensionality reduction and plots (3.3-3.4)
5. Clustering (3.5)
6. Outliers / OOS (3.6)
7. Perturbations and data quality (3.7)
8. Classification and rejection (3.8)
9. Optional advanced (3.9), if you did it
10. Limitations + short reflection (what surprised you / what was hard)

What to dump into the report each week:
- 1-2 figures that actually say something (not every plot from the notebook)
- a few numbers with units / split names (e.g. "macro-F1 on in-scope test")
- why you chose a method or hyperparameter
- one failure or weird result and what you think caused it
- FP / FN examples where they matter (OOS, confused intents)

Style tip: write like a lab note, not a blog. Short paragraphs. Copy numbers from the notebook so they stay consistent. Prefer saving figures to `figures/` and linking/embedding them in the report.

---

## Week 1: setup + data + representations (3.1, 3.2)

### Day 1-2: environment
- venv + `numpy pandas scikit-learn matplotlib seaborn plotly sentence-transformers jupyter`
- download the JSONs into `data/`
- create the notebook with sections 3.1 ... 3.8
- create empty `report/report.md` with the skeleton above
- note seed and package versions

Must: notebook runs, data loads, report file exists.
Nice: pinned `requirements.txt`.

Report: one sentence that you use CLINC150 / oos-eval, seed 42, and you will work on a fixed intent subset.

### Day 3-4: 3.1 Data
- check split sizes (expected: 15000/3000/4500 in-scope, 100/100/1000 OOS)
- pick 20-30 intents from >=4 domains, write the choice in a markdown cell
- same intents in train/val/test
- EDA: class counts, lengths (histogram + boxplot), duplicates, label conflicts, overlap across splits
- preprocessing: preferably lowercase + whitespace only. Keep stopwords, or prove that removing them does not kill intent meaning
- cross-split duplicates: drop from train/val, leave test alone. Count how many you removed
- keep `oos_*` aside as unknown queries

Must: subset + EDA + preprocessing decisions written down.
Checkpoint: you know queries per intent per split and whether train/val overlap.

Report:
- list the intents / domains and why that subset
- 1 table or short stats: sizes after filtering, removed duplicates
- preprocessing choice and one plot (length distribution or class counts)
- note any data issue you found (conflicts, weird short queries, etc.)

### Day 5-7: 3.2 TF-IDF + embeddings
- word TF-IDF (e.g. 1-2 grams, no stopword removal), fit on train
- optional char TF-IDF (useful later for typos)
- embedding: `all-MiniLM-L6-v2` (or similar), do not train an LM from scratch. Cache `.npy`
- for ~8 queries show top neighbours in both spaces (cosine, L2 slide 18)
- normalization: TF-IDF L2 vs without, embedding raw vs unit. Show that after L2, cosine and Euclidean rankings match

Must: two representations + neighbour comparison + short note on how they differ.
Nice: char TF-IDF already now.

Report:
- how each representation is built (params matter: ngrams, model name)
- one neighbour table for a few queries (TF-IDF vs embedding)
- what normalization did
- one sentence: when TF-IDF looks better / when embedding looks better on your examples

End of week 1: clean data, two feature matrices, report sections 1-3 started.

---

## Week 2: dim reduction, viz, clustering (3.3, 3.4, 3.5)

### Day 8-10: 3.3 Dimensionality reduction
- PCA on embeddings: scree, cumulative variance, how many components for ~90% (L4)
- 2D/3D projections
- TruncatedSVD on sparse TF-IDF
- t-SNE (not UMAP; UMAP is not on the slides): perplexity 5/30/50 + a few seeds. Plot only
- curves: logistic regression on val at 2,5,10,20,50,100,... components

Must: PCA + t-SNE + one components-vs-val-score curve.
Note: overlap in 2D does not mean overlap in 384D. Blob size in t-SNE also does not mean class size.

Report:
- scree / cumulative variance plot + how many components you keep later
- one 2D PCA figure colored by domain or intent
- the components vs validation score curve and what you pick
- short warning about reading too much into t-SNE geometry

### Day 11: 3.4 Plotly
- interactive 2D scatter (PCA or t-SNE)
- color by intent / domain / in-scope vs OOS
- hover = original text
- if too many points, sample
- save `.html` under `figures/`

Must: one useful Plotly plot + short discussion of what the plot makes look wrong.

Report:
- link or screenshot of the interactive plot
- 2-3 observations from hovering (e.g. close points with different intents)
- what is misleading about the projection

### Day 12-14: 3.5 Clustering
Run on in-scope train, in original or moderately reduced space (embedding or PCA-50), not on the 2D plot.

- K-Means (k-means++): sweep k, including k=#domains and k=#intents
- Hierarchical: single / complete / average / Ward + dendrogram on a sample
- DBSCAN: eps from k-distance plot, grid eps and min_samples; count noise
- metrics: silhouette, ARI and/or NMI vs intent and vs domain
- for DBSCAN: silhouette on non-noise; ARI with noise as its own group and without noise

Must: 3 methods + table + 1-2 takeaways (e.g. single linkage chains, k=domains vs k=intents).
Nice: embedding vs TF-IDF-SVD comparison.

Report:
- metric table for the three methods
- best settings and what they recover (domains? intents? neither?)
- one dendrogram or cluster example that failed in an interesting way
- conclusion in plain words: does unsupervised structure match labels?

End of week 2: you understand the geometry, unsupervised part done, report sections 4-5 filled.

---

## Week 3: outliers + perturbations (3.6, 3.7)

### Day 15-18: 3.6 Outlier / OOS
Fit only on in-scope train. Thresholds on val (+ `oos_val`). Test once.

Take at least 2 (better 3) methods from L3:
- distance: mean cosine distance to k nearest train neighbours
- density: LOF with `novelty=True`
- Isolation Forest (e.g. on PCA-50)

What to do:
- weirdest in-scope train queries + their neighbours
- score histograms: in-scope vs OOS
- threshold = best OOS F1 on validation
- on test: AUROC + OOS precision/recall/F1 + FP and FN examples
- write explicitly: unknown intent != geometric outlier. OOS can sit near a known intent

Must: 2 methods, threshold on val, metrics on test, FP/FN.
Remember: `oos_test` has 1000 points, your in-scope test subset is smaller, so precision depends on that mix.

Report:
- method + feature space + how the threshold was chosen
- histogram or score distribution plot
- test metrics table (AUROC, P/R/F1)
- a few FP and FN queries with short comments
- the "unknown != outlier" point in your own words

### Day 19-21: 3.7 Perturbations and data quality
- 2 intent-preserving change types: e.g. typos (swap/delete/insert/replace) and filler words (`um`, `please`, `hey`)
- 3 levels per type, seeded generator
- ~30 original/perturbed pairs for manual check
- cosine distance original vs modified (word TF-IDF, char, embedding)
- top-10 neighbour overlap before and after
- separately, data quality with fixed test: train size (e.g. 10/25/50/100 per class) or label noise (0/10/20/40%), at least 3 levels, a few seeds

Must: 2 perturbation types + sample table + one data-quality experiment.
Nice: show that typos hurt word TF-IDF more than char TF-IDF.

Report:
- how you generate perturbations (rules + levels)
- sample table of original vs perturbed (10-15 rows is enough)
- distance / neighbour-overlap results by level and representation
- data-quality plot or table (score vs train size or noise rate)
- what broke first and what stayed stable

End of week 3: OOS detection works, you know what hurts representations, report sections 6-7 filled.

---

## Week 4: classification + finish report (+ optional 3.9)

### Day 22-25: 3.8 Classification
- baseline: majority / DummyClassifier
- at least 2 models: e.g. Logistic Regression, Linear SVM, k-NN (cosine), Random Forest
- each on TF-IDF and on embeddings
- model selection on validation
- on in-scope test: accuracy, macro-F1, per-class P/R, confusion matrix
- same models on perturbed test: how score drops with level, which intents die first
- augmentation: add corrupted copies only to train (different seed than test), compare on clean and perturbed
- OOS rejection: e.g. 1 - max proba vs distance from 3.6, threshold on val. Report in-scope and OOS metrics separately. Probabilities are not calibrated (L5)

Must: baseline + 2 models, both representations, confusion matrix, perturbed eval, one rejection rule.
Nice: augmentation.

Report:
- model comparison table (val choice + test scores)
- confusion matrix figure and which intents get mixed
- perturbed-test curve or table
- augmentation result if you did it
- rejection rule, threshold choice, in-scope vs OOS metrics
- one clear recommendation: which setup you would keep and why

### Day 26: 3.9 optional (only if time left)
- A: fine-tune DistilBERT on the same intents, pick epoch on val
- or B: zero-shot decision model from the brief
- compare accuracy / macro-F1 / OOS / perturbations / runtime
Do not start 3.9 if 3.1-3.8 are unfinished.

Report: short subsection with comparison to your classical models. Skip this chapter if you skipped 3.9.

### Day 27-28: report polish and cleanup
You hand in:
- notebook with seeds, choices, dependencies
- report: data choice, methods, selected plots, mistakes, limits, reflection "what surprised me / what was hard"

Before submit:
- Restart kernel, Run All, no errors
- numbers in the report match the notebook
- nowhere did you tune on test
- you can say 2-3 sentences about each section in a viva
- report has all filled sections, figures referenced, no TODO leftovers

Report finishing pass:
- cut duplicate plots, keep the ones you discuss
- add limitations (subset size, English-only, MiniLM not fine-tuned, class imbalance with OOS, etc.)
- write the reflection last, after you actually saw the results
- skim once for "we claim X but never show X"

---

## Quick brief -> lecture map

3.1 subset, EDA, preprocessing -> L2, L3 leakage
3.2 TF-IDF, embedding, neighbours -> L7, L2 cosine
3.3 PCA, t-SNE, components vs score -> L4
3.4 Plotly -> L2 plots
3.5 K-Means, hierarchical, DBSCAN -> L5
3.6 LOF / IF / distance OOS -> L3
3.7 typos, fillers, data quality -> L3 data quality
3.8 LR/SVM/kNN + rejection -> L5
3.9 BERT / decision model -> optional

## If you fall behind

If you only have ~3h/week: do must items only, skip 3.9, keep the report short but filled every week.
If one week collapses: do not cut 3.1/3.2 and do not cut leakage discipline. Better simplify 3.5 (fewer grids) or 3.7 (one perturbation type at 3 levels + a short data-quality run).

Dependency order:
data -> representations -> (PCA/t-SNE || clustering) -> outliers
representations -> classification
perturbations after representations, ideally before final 3.8
rejection at the end of 3.8, because it needs a classifier + a score from 3.6

Each week leave 30-60 min for notebook markdown and for pasting the matching report section. Then week 4 is mostly polish, not writing from zero.
