# Dataset sources, preparation and usage conditions

Datasets are independent; the recommender never combines records across sources. All counts are for the prepared catalogs; the original archive may contain additional users, items or records. The software and third-party datasets have separate terms.

| Catalog | Source | Local preparation |
| --- | --- | --- |
| Amazon Video Games, All Beauty, Industrial & Scientific | [Amazon Reviews 2023, McAuley Lab](https://amazon-reviews-2023.github.io/data_processing/5core.html) | Official 5-core ratings and matched item metadata; no review text or global review totals used in scoring. |
| MovieLens Movies | [GroupLens latest-small](https://grouplens.org/datasets/movielens/latest/) | Prepared rating and movie metadata tables with matching item IDs, bundled under the [original license](../dataset/additional-datasets/movielens/SOURCE_LICENSE.txt). |
| Last.fm Music | [HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) | Implicit artist-listening interactions and community tags; no audio or tracks. |
| Delicious Web Bookmarks | [HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) | Deduplicated user/bookmark events; iterative minimum three events per user, two per item. |
| Book-Crossing Books | [Educational source archive](https://cdn.freecodecamp.org/project-data/books/book-crossings.zip) | Explicit 1–10 ratings, iterative 5-core subset, book metadata only; no user demographics. |

## Redistribution

MovieLens is bundled in transformed tabular form, retaining GroupLens's original research/non-commercial license and citation requirements. Commercial/revenue-bearing use of the data requires GroupLens permission. The release does not imply endorsement. The Amazon Reviews 2023 maintainers [explain that they cannot assign a dataset license](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1); Amazon data and derived model artifacts are not distributed here. HetRec source READMEs permit non-commercial use; Book-Crossing is made available for acknowledged research use. Those sources are acquired locally via the reproducible downloader rather than republished. Review source terms before any use beyond the permitted scope.

The dashboard screenshots show brief product examples for illustrating the application; product names and imagery remain the property of their respective owners.

## Citations

- Yupeng Hou et al. (2024). Bridging Language and Items for Retrieval and Recommendation. ACL 2024. [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/).
- F. Maxwell Harper and Joseph A. Konstan (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4). [DOI](https://doi.org/10.1145/2827872).
- I. Cantador, P. Brusilovsky and T. Kuflik (2011). Second Workshop on Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011). Source services Last.fm and Delicious.
- Cai-Nicolas Ziegler, Sean M. McNee, Joseph A. Konstan, and Georg Lausen (2005). Improving Recommendation Lists Through Topic Diversification. WWW 2005. [DOI](https://doi.org/10.1145/1060745.1060754).
