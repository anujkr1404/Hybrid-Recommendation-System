# Hybrid Recommendation System

A personalized e-commerce recommendation system for video games and related products. The system combines popularity, item-to-item collaborative filtering and content-based recommendations in an explainable hybrid. A Streamlit interface supports new shoppers, anonymized historical shopper profiles, catalog search, liking items, and interactive method comparison. The existing dataset workspace includes Amazon Video Games and any locally prepared catalogs; the custom dataset workspace trains the same methods on mapped tabular datasets from other domains.

## Dashboard

**Personalized product discovery:** Choose an existing dataset, search the catalog or like products, select a shopper profile and switch between recommendation methods.

![Video Games personalized recommendations](docs/screenshots/recommendations.png)

**Model evaluation:** Compare Precision@10, Recall@10, NDCG@10 and catalog coverage on held-out data. Results are computed, not hard-coded.

![Video Games evaluation dashboard](docs/screenshots/evaluation.png)

**Custom datasets:** Upload interaction history and optional item details, confirm column roles and content features, then train and evaluate.

![Custom dataset upload](docs/screenshots/upload.png)

Screenshots show the local application with the Amazon Video Games dataset (product names and thumbnails retain their respective owners' rights). No user account identifiers are displayed.

## Quick start

Python 3.12 recommended. From the repository root:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m scripts.setup_datasets --datasets movielens
streamlit run app.py --server.port 8504
```

Open http://localhost:8504. A prepared MovieLens dataset is included under its original usage conditions, so the first run can also train it locally without a download. No API key or GPU is required.

### Enable all seven existing datasets

```bash
python -m scripts.setup_datasets --datasets all
```

The script downloads the original datasets from their source distributions, prepares compatible interaction and item-detail files, verifies mappings and trains separate recommendation models. It reuses local files. Allow several minutes and roughly 0.7–1 GB of disk space, depending on dataset versions. To select individual datasets:

```bash
python -m scripts.setup_datasets --datasets video-games lastfm
```

Add `--no-pretrain` to prepare the tables without fitting additional models. To use Video Games after this option, run `python -m scripts.train_video_games`. Other prepared catalogs train on first selection if a cached model is unavailable.

See [dataset sources and usage conditions](docs/DATASETS.md). MovieLens is distributed with its original license; other datasets and their derived artifacts are obtained locally through the setup script rather than redistributed. Review the original terms before usage.

### Run tests

```bash
python -m pytest -q
```

Optional dataset-specific tests skip when their local data or fitted model is absent. All 17 tests passed in the complete development installation. A fresh release with only the bundled MovieLens data also passed its 15 applicable tests (two dataset-specific skips).

## Architecture and algorithms

```mermaid
flowchart LR
  A[Historical ratings] --> B[Clean and chronological split]
  M[Product metadata] --> E[TF-IDF features]
  B --> C[Popularity]
  B --> D[Item-item collaborative filtering]
  E --> F[Content similarity]
  C --> G[Hybrid ranking]
  D --> G
  F --> G
  U[Shopper history or liked products] --> G
  G --> H[Exclude seen items and return Top K]
  H --> I[Streamlit dashboard]
```

- **Input preparation:** validate 1–5 ratings, remove invalid records and duplicate user-item pairs, join metadata by parent ASIN.
- **Popularity:** log-scaled count of ratings at least four stars; optionally applies exponential time decay (validation selects no decay or a 180-, 365-, or 730-day half-life). Provides a cold-start fallback.
- **Collaborative filtering:** binary sparse positive user-item interaction matrix, item-to-item cosine similarity and significance shrinkage (co-rating count divided by count plus 10). Compute similarities in blocks and retain 80 neighbors per item, rather than storing a dense full-item matrix.
- **Content-based filtering:** English TF-IDF unigrams and bigrams (maximum 30,000 features), based on title, categories, description, features, store and details. Product-item cosine similarities are stored as sparse top-neighbor matrices. Historical aggregated rating and review counts are deliberately excluded from content features.
- **Hybrid:** normalize each candidate score by its maximum, blend collaborative/content/popularity weights, and select weights using validation NDCG. If a signal is absent, redistribute weights over available signals. Use popularity when history is empty.
- **Serving:** aggregate neighbor similarities over positively rated or explicitly liked items; never recommend a previously reviewed or liked product. Popularity breaks ties. Ranking score is relative, not a probability or predicted star rating.

## Evaluation

Use global chronological 80/10/10 interaction splits; training learns only from the earliest interactions. Validation selects the popularity decay and tunes a predefined hybrid weight grid. The collaborative and popularity models are then refitted on the combined training and validation periods, keeping the test period untouched during fitting. Test evaluates the selected hybrid and three baselines on later positive ratings (4–5 stars), with earlier observed interactions available as user history and excluded from candidates. The final test-user sample excludes the exploratory run's test-user sample. Up to 1,000 eligible warm-start users per split are sampled with fixed random seeds; rank against the full catalog, not sampled distractors. Catalog coverage reports the fraction of catalog recommended across evaluated users.

- Precision@K: relevant recommendations divided by K.
- Recall@K: relevant recommendations divided by held-out relevant items.
- NDCG@K: rank-sensitive relevance, normalized by the best possible ordering.
- Catalog coverage: unique recommended items divided by catalog size.

The catalog uses available metadata as a retrospective snapshot; item availability dates and metadata versions are not established, so this is an offline benchmark, not a fully time-versioned production simulation. Unobserved items are not necessarily disliked. Warm-start evaluation excludes users without earlier positive interactions. Metrics do not establish live sales lift. The simpler baseline may outperform the hybrid; the dashboard reports actual results.

## Verified results

Final held-out temporal benchmark, Top 10; 1,000 reproducibly sampled warm-start test users (disjoint from the initial exploratory test sample). The final hybrid scored highest on precision, recall and NDCG, although absolute scores remain low on this sparse, full-catalog, long-horizon benchmark.

| Approach | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.32% | 1.30% | 0.81% | 0.05% |
| Collaborative | 0.21% | 0.80% | 0.68% | 15.87% |
| Content | 0.26% | 1.15% | 0.63% | 21.52% |
| Hybrid | 0.43% | 1.86% | 1.09% | 0.57% |

Validation selected a 365-day popularity half-life and 15% collaborative / 15% content / 70% popularity weights. These results must not be described as production accuracy. The content-only approach provides the widest catalog coverage; the hybrid favors popular products. Full metrics, candidate validation scores and dataset counts are in `artifacts/metrics.json`.

## Project structure

```text
Hybrid-Recommendation-System/
├── app.py                         # Streamlit entry point
├── recsys/
│   ├── recommender.py             # Sparse scoring and top-K retrieval
│   ├── train.py                   # Built-in data and evaluation pipeline
│   ├── generic.py                 # Schema mapping, features, generic model fitting
│   ├── dataset_ui.py              # Upload and mapping workflow
│   └── existing_datasets.py       # Predefined dataset registry
├── scripts/
│   ├── setup_datasets.py          # Download, prepare and train datasets
│   ├── prepare_datasets.py        # Source-specific preparation
│   ├── train_video_games.py       # Original dataset training command
│   └── train_custom.py            # Reusable mapped-data training command
├── dataset/
│   └── additional-datasets/       # Manifest and bundled MovieLens subset
├── docs/
│   ├── DATASETS.md                # Data provenance and terms
│   └── screenshots/               # Actual interface captures
├── tests/                         # Core, generic and Streamlit tests
├── .streamlit/config.toml         # Dashboard styling
└── requirements.txt
```

Generated artifacts, local source datasets, credentials, virtual environments and training logs are excluded from version control.

## Technology stack

Python, NumPy, pandas, SciPy sparse matrices, scikit-learn (TF-IDF and cosine normalization), Streamlit, pytest and uv. All recommendation inference runs locally. No neural network is needed for this version.

## Existing dataset workspace

Choose **Use existing dataset** in the sidebar and select a locally available catalog. The dashboard loads the saved model (or fits it automatically if a model has not been prepared yet). Each catalog has separate model artifacts and preferences are reset when switching datasets. Alternatively, select **Custom dataset** to upload your own files.

After running setup, the local prepared catalogs are stored under `dataset/additional-datasets/`. Every prepared folder has an upload-ready `interactions.csv`, `items.csv`, `mapping.json` and a source README. The prepared catalog is detected from the manifest, so additional entries can be added without changing the UI. To pretrain models locally, run `python -m recsys.existing_datasets`; to regenerate prepared tables from downloaded originals, use `python -m scripts.prepare_datasets <dataset-id>`.

| Existing dataset | Interactions | Users | Items |
| --- | ---: | ---: | ---: |
| Amazon Video Games | 814,586 | 94,762 | 25,612 |
| [Last.fm Music](https://grouplens.org/datasets/hetrec-2011/) | 92,834 | 1,892 | 17,632 |
| [Delicious Web Bookmarks](https://grouplens.org/datasets/hetrec-2011/) | 59,361 | 1,682 | 23,976 |
| [Book-Crossing Books](https://cdn.freecodecamp.org/project-data/books/book-crossings.zip) | 115,219 | 6,851 | 9,085 |
| [Amazon Beauty Products](https://amazon-reviews-2023.github.io/data_processing/5core.html) | 2,535 | 253 | 356 |
| [Amazon Industrial & Scientific](https://amazon-reviews-2023.github.io/data_processing/5core.html) | 412,947 | 50,985 | 25,848 |
| [MovieLens Movies](https://grouplens.org/datasets/movielens/latest/) | 100,836 | 610 | 9,724 |

The counts refer to the prepared versions. Book-Crossing excludes implicit 0 ratings and uses a local iterative 5-core subset; Delicious uses repeated user–bookmark interactions; Last.fm uses implicit artist play events; Amazon uses official category 5-core data. No user demographics are used. Only the prepared MovieLens dataset, with its original license and attribution, is bundled; other source files, prepared data and model artifacts are downloaded/generated locally. Review the original terms before redistribution. The datasets are independent and never mixed.

## Custom dataset workspace (v2)

Choose **Custom dataset** in the sidebar. This does not modify the built-in data or its trained artifacts.

1. Upload an interactions table (required) and optional item catalog. Supported formats are CSV, TSV, gzip-compressed CSV/TSV/JSONL, JSON records, JSONL and Parquet.
2. Confirm the suggested columns for user ID, item ID, numeric feedback and timestamp. For a separate item catalog, map its matching item ID. A display name and category are optional.
3. If a feedback column is mapped, choose a positive-feedback threshold; higher values are treated as positive preferences. Without a feedback column, each event is considered positive (e.g. clicks or purchases). Do not supply data with mixed positive/negative events as implicit feedback unless filtered first.
4. Review suggested feature groups and choose the item-level columns yourself:
   - Text: TF-IDF, limited to 30,000 unigram/bigram features.
   - Categories: sparse one-hot representation; cap each field to 1,000 frequently occurring values.
   - Numeric: quantile-bin one-hot encoding, at most ten bins per field.
   Feature blocks are normalized and concatenated before cosine similarity; IDs, labels, timestamps and interaction outcomes must not be content features. Review selections for leakage, especially future-derived information and user-specific attributes.
5. Select the confirmation checkbox and **Train and evaluate dataset**. The system cleans invalid IDs/feedback/timestamps, deduplicates user-item pairs (latest timestamp if present), joins item metadata and reports removed rows, duplicate pairs and missing metadata. A stable first available item-level value is used if combined metadata is repeated.
6. Explore recommendations, select a profile or like items, change the recommendation method, compare metrics and download the evaluation/mapping JSON. Select **Configure / upload new dataset** to train another model. Switch back to the built-in catalog at any time.

### Expected table schemas

Separate ratings (or interactions) file:

| userId | movieId | rating | timestamp |
| --- | --- | ---: | --- |
| U01 | M100 | 5 | 2024-01-10 |
| U01 | M101 | 4 | 2024-02-02 |

Optional item details file:

| movieId | title | genre | release_year |
| --- | --- | --- | ---: |
| M100 | Example Movie A | Action | 2019 |
| M101 | Example Movie B | Drama | 2021 |

For shopping data, the analogous columns might be customer_id, product_id, quantity, event_time, product_name, brand, price and category. Columns can have different names; the user confirms their roles. You can use a single combined table if it already includes item attributes. The dataset must contain genuine user-item interactions; an item catalog alone cannot train collaborative filtering.

### Evaluation and limitations

A mapped timestamp enables chronological 80/10/10 splitting. Without a timestamp, a fixed-seed per-user holdout reserves two distinct positive items for users with at least three positives. No-timestamp metrics cannot establish temporal generalization. Validation selects hybrid weights; the final collaborative and popularity models refit on training and validation, then evaluate against the test set. No eligible validation users means default weights; no eligible test users means no metric is reported. Cold-start recommendations fall back to popularity; no usable item features means content-based ranking also falls back to popularity.

The custom engine supports up to two million input rows per table and 50,000 interacted items in this local prototype, with Streamlit's upload-size limit. Runtime and memory depend on sparsity, catalog size and metadata. Uploaded models and preferences are held in the current browser session; refreshing/closing the session may require training again. Files remain on the local server; no API or external model service is used, and uploaded image URLs are not automatically fetched.

For a reproducible offline model, download the mapping JSON from the evaluation tab and run:

```bash
python -m scripts.train_custom ratings.csv --metadata movies.csv --mapping recommendation-evaluation.json --output custom-artifacts
```

Omit `--metadata` for a combined table. The command writes sparse model artifacts to a separate output folder, which can be loaded by `Recommender.load`; it does not replace the built-in artifacts.

### Verification

The automated suite covers original Video Games behavior, input formats and identifier preservation, feature encoding, timestamp parsing, separate and combined datasets, implicit/explicit feedback, disjoint evaluation, cases with no eligible test users, actual file upload widgets, feature confirmation, training, personalized recommendations and switching back to Video Games.

A locally run development smoke test used the official [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) dataset: 100,836 ratings, 610 users, 9,724 rated items, and 25 eligible test users with the global chronological split. With title as text and genres as categorical content, the hybrid scored NDCG@10 0.1293, compared with collaborative 0.1223, popularity 0.1008 and content 0.0211. These are diagnostics, not stable research benchmarks or production performance. The prepared MovieLens tables are bundled under the original source terms; original archives and other source datasets remain local.
