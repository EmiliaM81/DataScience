# CLINC150 intent analysis report

We use CLINC150 from oos-eval (`data_full.json` + `domains.json`). Default `SEED = 42`; t-SNE, label noise and train size also use seeds 0 and 7; train augmentation uses seed bases 9000/9100. Work is on a fixed intent subset across train/val/test. Main packages in the notebook: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2, seaborn 0.13.2, plotly 7.3.0, sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1. Notebook: `clinc150_project.ipynb` (Restart + Run All checked; embeddings / DistilBERT weights cached under `data/`).

## 1. Intro

Project looks at intent queries from CLINC150: how they sit in TF-IDF / embedding space, clustering, OOS detection, and a few classifiers with rejection. Not a production bot - just methods from the lectures on a smaller, fixed subset.

## 2. Data and preprocessing (3.1)

Subset: 24 intents from 6 domains (4 each).

- banking: balance, transfer, pay_bill, bill_due
- credit_cards: credit_limit, credit_limit_change, report_lost_card, card_declined
- travel: book_flight, flight_status, book_hotel, lost_luggage
- kitchen_and_dining: restaurant_reservation, cancel_reservation, recipe, calories
- home: reminder, reminder_update, todo_list, todo_list_update
- auto_and_commute: oil_change_when, oil_change_how, directions, traffic

Why this set: each domain has a confusing pair. With `oil_change_when` / `oil_change_how` you can see why dumping stopwords is a bad idea. Domain labels are taken from `domains.json` and checked against this grouping.

Sizes after filtering (before dedup): train 2400, val 480, test 720 - always 100 / 20 / 30 per intent. OOS left aside: 100 / 100 / 1000.

Cross-split duplicates: 1 train&val overlap, which is also a label conflict - `what is on my to do list` is `todo_list` in train and `reminder` in val. Dropped that row from train (train 2399 left). Val/test untouched. No within-split duplicates.

Preprocessing: lowercase + collapse whitespace. Stopwords kept on purpose. No stemming / lemmatization.

Length-wise train queries are short (median ~9 tokens; a few 2-token ones like `pay electric`). Class counts are balanced by construction (100 / 20 / 30 before the train drop).

![class counts and lengths](../figures/3_1_counts_lengths.png)

## 3. Representations (3.2)

Word TF-IDF: unigrams + bigrams, `min_df=2`, L2, stopwords kept. Fit on train only (vocab 2902, shape 2399 x 2902). Char TF-IDF is `char_wb` 3-5 grams, same `min_df` and L2 (vocab 8203). Val, test and OOS only go through `transform`. Embeddings are `all-MiniLM-L6-v2`, 384-d, not fine-tuned. Cached under `data/embeddings/`. The model already returns unit vectors (row norm is 1.0).

Neighbours use cosine, self excluded. On all of train, fraction of top-5 neighbours with the same intent: word TF-IDF 0.847, char TF-IDF 0.853, MiniLM 0.939. Char is basically tied with word here; the char model is mostly for typos later.

![top-5 same-intent rate](../figures/3_2_neighbour_intent_rate.png)

A few queries where they disagree (same/5 = how many of the top 5 keep the true intent):

- `file a report for a lost american express card` (report_lost_card). Word nearest is a credit_limit query about an american express card (0/5). MiniLM nearest is `i need to report a lost card` (5/5).
- `how high in calories is pork` (calories). Word matches `how do i fry pork chops` (recipe, 0/5). MiniLM goes to other calorie questions (5/5).
- `cancel the reservation at olive garden for tommy` (cancel_reservation). Word sticks to "olive garden" and lands on restaurant_reservation (0/5). MiniLM stays on cancel (5/5).
- `i want a good recipe that shows me how to bake chocolate chip cookies from scratch` (recipe). Word stays on recipe (5/5). MiniLM only gets 1/5 and drifts toward cookie calories.
- `do i have cleaning the counters on my to-do list` (todo_list). Word still has 4/5 on todo_list. MiniLM nearest is `put cleaning on my to do list` (todo_list_update, 0/5).

Word TF-IDF is better when the intent rides on a repeated content word and the embedding slides into a related intent. Embeddings are better when the shared token is a brand, a place name, or a pattern like "how high", and the intent is really the verb.

Normalization, same 8 queries, top-10: cosine order equals Euclidean order for L2 TF-IDF (100%) and not for TF-IDF with `norm=None` (0%). MiniLM already matches because it is unit length. Multiply each embedding by a random scale in [0.3, 3] and the orders disagree (0%); L2-normalizing again brings the match back to 100%. Cosine and Euclidean are the same ranking only when vectors have the same length.

## 4. Dimensionality reduction and plots (3.3-3.4)

PCA on MiniLM (fit on train). 90% variance needs 130 components, 95% needs 184. First 2 only cover ~14%, so a 2D plot is a sketch, not the real geometry. PCA-50 keeps ~72% and is what we keep for clustering / OOS later.

![PCA scree / cumulative variance](../figures/3_3_pca_scree.png)

In the 2D PCA below, banking and credit_cards sit on the left and overlap, travel is lower-right, auto_and_commute splits (oil-change queries go up, directions/traffic stay lower). That split is a reminder that "domain" is not one blob.

![PCA 2D by domain](../figures/3_3_pca2d_domain.png)

TruncatedSVD-100 on word TF-IDF only explains ~42% variance; domains look more mixed in 2D than with embedding PCA (`figures/3_3_svd_cumvar.png`, `figures/3_3_svd2d_domain.png`).

t-SNE is plot-only, run on PCA-50 with `init="random"`, perplexity 5/30/50 and seeds 42/0/7 (`figures/3_3_tsne_grid.png`). Perplexity 5 is stringy; 30 and 50 show clearer domain groups. Changing the seed rearranges the layout quite a bit, so no single run is "the" geometry. Do not read blob size or gaps as class size or real distance - and overlap in 2D does not mean overlap in 384D.

LogReg on PCA dims, macro-F1 on val: 2→0.31, 5→0.81, 10→0.91, 20→0.94, 50→0.95, 100→0.954, 200/384→0.956. Smallest n within 0.5pp of best is 100. PCA-50 is already close enough for the unsupervised parts.

![components vs val macro-F1](../figures/3_3_components_vs_f1.png)

Interactive Plotly on the same PCA-2 coords: `figures/3_4_pca2d_domain.html` and `3_4_pca2d_intent.html` (train only), `3_4_pca2d_scope.html` (train + `oos_val`). Hover is the actual query. A few close points that look wrong after hovering: `help me a great hotel in vegas...` (book_hotel) next to a flight booking; `is there anyway, i can report my card being stolen` (report_lost_card) next to a credit_limit_change about raising a Discover limit; `i want to have a table for 2 at the broadmore...` (restaurant_reservation) next to booking a hotel in Pittsburgh. OOS is not an island here - red points sit inside the in-scope cloud - so 2D does not show "unknown" as far-away outliers. Intent coloring is only usable with hover; the legend alone is noise.

## 5. Clustering (3.5)

All on in-scope train, PCA-50 MiniLM (not the 2D plot). Summary numbers in `figures/3_5_cluster_summary.csv`.

K-Means (k-means++): at k=6 (=#domains) ARI vs domain is 0.73 and vs intent only 0.31. Majority-domain share per cluster is high for banking / home / credit_cards, but travel splits and kitchen mixes with part of travel. At k=24 (=#intents) ARI vs intent jumps to 0.86 (NMI 0.93) and domain ARI drops to 0.36. Best silhouette is at k=16 (0.27), not at either true label count - silhouette alone would not pick k=24.

![K-Means curves](../figures/3_5_kmeans_curves.png)

Hierarchical: dendrogram on a stratified sample of 192 queries (`figures/3_5_dendrograms.png`); metrics on full train. Single linkage is basically broken here (ARI_intent 0.14 at k=24, negative silhouette) - classic chaining. Ward at k=24 is close to K-Means (ARI_intent 0.84). Complete / average sit in between (~0.75-0.76).

DBSCAN: k-distance plot on 10-NN (`figures/3_5_kdistance.png`), then a grid over eps / min_samples. The reported setting is taken from the plot, not from ARI: eps = p85 = 0.597, min_samples = 10, 14 clusters, 91 noise (~4%). Silhouette on non-noise 0.22; ARI vs intent 0.43 / vs domain 0.59 (0.44 / 0.62 if noise rows are dropped). Smaller eps in the grid can raise intent ARI, but that would be choosing hyperparameters with labels. Density clustering finds some domain-ish structure and does not recover a clean 24-intent partition.

Distance metric on the same PCA-50 space (`figures/3_5_metric_compare.csv`): complete / average hierarchical stay close (ARI_intent 0.75-0.76 with euclidean, 0.69-0.70 with cosine). Single linkage gets worse with cosine (0.04 vs 0.14). DBSCAN with the same p85 rule: cosine gives 12 clusters and 119 noise, vs 14 / 91 with euclidean. PCA-50 is not unit length, so cosine and euclidean can rank neighbours differently. K-Means stays euclidean because that is how the algorithm is defined.

![cosine vs euclidean clustering](../figures/3_5_metric_compare.png)

Same cuts on TF-IDF TruncatedSVD-50 (nice comparison): K-Means k=24 ARI_intent 0.43 vs MiniLM 0.86; k=6 ARI_domain 0.12 vs 0.73. Ward follows the same gap. Sparse TF-IDF geometry is a lot less clusterable into the label structure than MiniLM PCA-50.

![MiniLM PCA-50 vs TF-IDF SVD-50 clustering](../figures/3_5_space_compare.png)

Takeaway: unsupervised geometry matches labels when you ask for the right k (domains vs intents) and when the space is the embedding one. Single linkage does not. DBSCAN does not replace knowing k.

## 6. Outliers / OOS (3.6)

Detectors fit on in-scope train only. Threshold = best OOS F1 on val + `oos_val`. Test once. Three scores (higher = more OOS-like): mean cosine distance to 10 NN in full MiniLM, LOF (`novelty=True`) on PCA-50, Isolation Forest on PCA-50.

Test metrics (`figures/3_6_oos_metrics.csv`):

- knn_cosine: val F1 0.95, test AUROC 0.99, P 0.99, R 0.87, F1 0.92
- lof: val F1 0.69, test AUROC 0.89, P 0.89, R 0.76, F1 0.82
- iforest: val F1 0.31, test AUROC 0.44, P 0.59, R 0.97, F1 0.73

kNN wins. IF basically does not separate the two classes on PCA-50 - OOS is not "isolated", it sits in the same cloud, so the score ranking is close to noise (AUROC < 0.5).

![OOS score histograms on val](../figures/3_6_score_hist_val.png)

Weirdest in-scope train (by kNN distance) are mostly odd `directions` queries - dog groomer in Charlotte, Applebees near Empire State - whose neighbours jump to hotels / reservations. That is "weird phrasing", not "wrong intent".

FP for kNN on test: slangy but in-scope (`what are my coffers at` = balance), a dispensary directions query, and one suspicious label (`repeat what the weather will be like` marked `transfer`). FN OOS that slip through look like near-intent traffic: `what's my current electric bill`, `what credit cards i have open`, short `do laundry`. So unknown intent != geometric outlier - a lot of OOS just looks like a sibling of something we already have.

## 7. Perturbations and data quality (3.7)

Two seeded generators, 3 levels each:
- typos: swap / delete / insert / replace one character per level
- fillers: insert `um`, `uh`, `please`, `hey`, `like`, `you know`, `basically`

I spot-checked the ~60 sample pairs in `figures/3_7_perturb_samples.csv` - intent stays clear (fillers just pad; typos stay readable). Examples:

- oil_change_how / typo 1: `what oil should i use for an oil change and how do i do it` → `... oil cxange ...`
- oil_change_how / filler 1: same query → `what oil should i um use for an oil change ...`
- credit_limit_change / typo 2: `i would like to increase my credit limit, can i do so by 500 dollars` → `i would lik eto iqcrease my credit limit ...`
- credit_limit_change / filler 2: same → `please basically i would like to increase my credit limit ...`
- oil_change_how / typo 3: `diy oil change` → `diy oipn cahnge`
- oil_change_how / filler 3: `diy oil change` → `basically diy oil change uh hey`

Distances / neighbour overlap on the full in-scope test set (`figures/3_7_perturb_distances.csv`):

- typo level 3: mean cos-dist word 0.30 / char 0.19 / MiniLM 0.36; top-10 overlap 0.52 / 0.73 / 0.48
- filler level 3: cos-dist 0.19 / 0.17 / 0.10; overlap 0.77 / 0.83 / 0.77

![perturbation cosine distance](../figures/3_7_perturb_cosdist.png)

![neighbour overlap under perturbations](../figures/3_7_perturb_nn_overlap.png)

Char TF-IDF takes typos better than word TF-IDF (that was the point of fitting it in 3.2). Fillers barely move MiniLM. Neighbour identity under typos broke first.

Label noise on train, LogReg on MiniLM, clean test, seeds 42/0/7:

![label noise vs macro-F1](../figures/3_7_label_noise.png)

macro-F1 0.982 → ~0.978 (10%) → ~0.971 (20%) → ~0.966 (40%). Supervised score stays surprisingly stable even at 40% flips - with ~100 examples per class the linear head still has majority signal.

Same model, stratified train size (fixed clean test):

![train size vs macro-F1](../figures/3_7_train_size.png)

10 / 25 / 50 / 100 per class → mean macro-F1 ~0.951 / 0.963 / 0.976 / 0.982. Seed 7 is the weak draw at n=10 (0.934); the others already sit near 0.96. Most of the remaining gain is between 25 and 50 - after that you are polishing.

## 8. Classification and rejection (3.8)

Models: Dummy (majority), LogReg, LinearSVM, cosine kNN. Each on word TF-IDF and MiniLM. Pick = best val macro-F1: MiniLM + LinearSVM (0.962). Dummy accuracy is ~0.04 (one class out of 24); its macro-F1 is basically 0.

In-scope test (`figures/3_8_test_scores.csv`):

- MiniLM LinearSVM: acc / macro-F1 0.974
- MiniLM LogReg: 0.982 (better on test, but we did not re-pick after looking)
- word TF-IDF LinearSVM: 0.960; LogReg 0.936; kNN weaker on both

Confusion is mostly the pairs we expected: `directions`→`recipe` (3), `todo_list`↔`todo_list_update`, `reminder`↔`reminder_update`. `directions` has the worst recall (0.87). The three misses go to `recipe`: two "directions to phoenix" queries and a dispensary query next to Kentucky Fried Chicken.

![confusion matrix, val pick](../figures/3_8_confusion.png)

Perturbed test (same generators / seeds as 3.7): fillers barely move MiniLM (~0.97). Typos drop the val pick to ~0.90 / 0.86 / 0.80 at levels 1/2/3. Biggest recall hits at typo level 3: `credit_limit_change`, `lost_luggage`, `todo_list`.

![perturbed-test curve](../figures/3_8_perturbed_curve.png)

Train augmentation (typo+filler level 2 on train only, seed base 9000/9100 != test): MiniLM + LinearSVM goes 0.974 to 0.986 on clean test and 0.80 to 0.87 on typo level 3. Word TF-IDF barely moves. So the cheap corrupted copies help the embedding model more than the sparse one.

![train augmentation](../figures/3_8_augmentation.png)

OOS rejection (`figures/3_8_rejection.csv`): LogReg on MiniLM for `1 - max proba` vs kNN cosine distance from 3.6. Threshold = best OOS F1 on val + `oos_val`. kNN wins that val pick (0.95 vs 0.91). On test: max_proba OOS F1 0.94 (20 in-scope rejected), kNN 0.92 (9 rejected). Kept in-scope accuracy with the LogReg head stays ~0.98-0.99. Same kNN rejector on the val-picked LinearSVM keeps in-scope acc / macro-F1 0.980. Probabilities are not calibrated - `1-max_p` is only a ranking score.

What I would keep: MiniLM + LinearSVM (val pick), train augmentation if typos matter, and the kNN distance rejector from 3.6 rather than raw max-proba.

## 9. Optional advanced (3.9)

Fine-tuned `distilbert-base-uncased` on the same 24 intents (max_len 64, batch 16, lr 2e-5, 4 epochs). Epoch pick on val macro-F1: 0.877 to 0.931 to 0.954 to 0.960, so epoch 4. Weights cached under `data/models/` (not submitted). Softmax scores are not calibrated; `1-max_p` is only a ranking score.

![DistilBERT epoch selection](../figures/3_9_epoch_select.png)

Vs the 3.8 pick (`figures/3_9_vs_classical.csv`):

- clean test: DistilBERT 0.968 macro-F1, MiniLM+LinearSVM 0.974
- typo level 3: 0.76 vs 0.80; filler level 3: both ~0.96
- OOS with DistilBERT `1-max_p` (thr on val): test F1 0.90 / AUROC 0.98, still behind kNN distance from 3.6 (0.92)
- runtime: ~727s train on CPU (first run; wall time varies), ~5s to score 720 test queries

So end-to-end fine-tuning does not beat frozen MiniLM + a linear head on this subset.

![DistilBERT vs classical on perturbations](../figures/3_9_perturbed_curve.png)

## 10. Limitations + short reflection

Subset is 24 intents / English only. MiniLM was used frozen; DistilBERT was fine-tuned but only for 4 epochs on CPU. OOS test is 1000 vs 720 in-scope, so precision is tied to that mix - and the val threshold was tuned on a different mix (480 in-scope vs 100 OOS). t-SNE and 2D PCA are easy to over-read. Rejection scores are not probabilities. Thresholds and model picks stay on val (+ `oos_val`); test was only used for reporting (including the descriptive 3.7/3.8 tables), not for choosing hyperparameters.

What surprised me: label noise in 3.7 barely hurt LogReg, 10 train examples per class already give ~0.95 macro-F1 on MiniLM, Isolation Forest was useless for OOS because unknowns sit inside the cloud, and DistilBERT did not beat MiniLM+LinearSVM. What was hard: keeping leakage discipline (fit on train, thr on val) once the notebook got long, and not chasing test numbers when val and test disagreed by a point.
