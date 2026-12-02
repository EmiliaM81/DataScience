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

TODO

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
