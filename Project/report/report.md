# CLINC150 intent analysis report

We use CLINC150 from oos-eval (`data_full.json` + `domains.json`), fix `SEED = 42`, and work on a fixed intent subset across train/val/test.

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

Why this set: each domain has a confusing pair. With `oil_change_when` / `oil_change_how` you can see why dumping stopwords is a bad idea.

Sizes after filtering (before dedup): train 2400, val 480, test 720 - always 100 / 20 / 30 per intent. OOS left aside: 100 / 100 / 1000.

Cross-split duplicates: 1 train&val overlap, which is also a label conflict - `what is on my to do list` is `todo_list` in train and `reminder` in val. Dropped that row from train (train 2399 left). Val/test untouched. No within-split duplicates.

Preprocessing: lowercase + collapse whitespace. Stopwords kept on purpose. No stemming / lemmatization.

Length-wise train queries are short (median ~9 tokens; a few 2-token ones like `pay electric`). Class counts are balanced by construction.

Figures: `figures/3_1_counts_lengths.png`, `figures/3_1_length_hist.png`.

## 3. Representations (3.2)

Word TF-IDF: unigrams + bigrams, `min_df=2`, L2, stopwords kept. Fit on train only (vocab 2902, shape 2399 x 2902). Char TF-IDF is `char_wb` 3-5 grams, same `min_df` and L2 (vocab 8203). Val, test and OOS only go through `transform`. Embeddings are `all-MiniLM-L6-v2`, 384-d, not fine-tuned. Cached under `data/embeddings/`. The model already returns unit vectors (row norm is 1.0).

Neighbours use cosine, self excluded. On all of train, fraction of top-5 neighbours with the same intent: word TF-IDF 0.847, char TF-IDF 0.853, MiniLM 0.939. Char is basically tied with word here; the char model is mostly for typos later. Plot: `figures/3_2_neighbour_intent_rate.png`.

A few queries where they disagree (same/5 = how many of the top 5 keep the true intent):

- `file a report for a lost american express card` (report_lost_card). Word nearest is a credit_limit query about an american express card (0/5). MiniLM nearest is `i need to report a lost card` (5/5).
- `how high in calories is pork` (calories). Word matches `how do i fry pork chops` (recipe, 0/5). MiniLM goes to other calorie questions (5/5).
- `cancel the reservation at olive garden for tommy` (cancel_reservation). Word sticks to "olive garden" and lands on restaurant_reservation (0/5). MiniLM stays on cancel (5/5).
- `i want a good recipe that shows me how to bake chocolate chip cookies from scratch` (recipe). Word stays on recipe (5/5). MiniLM only gets 1/5 and drifts toward cookie calories.
- `do i have cleaning the counters on my to-do list` (todo_list). Word still has 4/5 on todo_list. MiniLM nearest is `put cleaning on my to do list` (todo_list_update, 0/5).

Word TF-IDF is better when the intent rides on a repeated content word and the embedding slides into a related intent. Embeddings are better when the shared token is a brand, a place name, or a pattern like "how high", and the intent is really the verb.

Normalization, same 8 queries, top-10: cosine order equals Euclidean order for L2 TF-IDF (100%) and not for TF-IDF with `norm=None` (0%). MiniLM already matches because it is unit length. Multiply each embedding by a random scale in [0.3, 3] and the orders disagree (0%); L2-normalizing again brings the match back to 100%. Cosine and Euclidean are the same ranking only when vectors have the same length.

## 4. Dimensionality reduction and plots (3.3-3.4)

TODO

## 5. Clustering (3.5)

TODO

## 6. Outliers / OOS (3.6)

TODO

## 7. Perturbations and data quality (3.7)

TODO

## 8. Classification and rejection (3.8)

TODO

## 9. Optional advanced (3.9)

Skip if not done.

## 10. Limitations + short reflection

TODO: what surprised you / what was hard
