---
myst:
   html_meta:
      title: AutoRAG - Abstention Filter
      description: Learn about the abstention filter passage filter module in AutoRAG
      keywords: AutoRAG,RAG,Advanced RAG,Passage Filter,abstention,trustworthy reranking
---
# Abstention Filter

Adapted from [Towards Trustworthy Reranking: A Simple yet Effective Abstention
Mechanism](https://arxiv.org/abs/2402.12997).

Reads a confidence value directly off the **previous result's score
distribution** (reference-free, no calibration labels needed) and decides whether
the reranker is trustworthy for each query.

📣 Unlike the other passage filters, this module can return an **empty** passage
set for a query. When the reranker looks unconfident, abstaining (dropping every
passage) is preferable to surfacing likely-irrelevant contexts to the generator.

## **Module Parameters**

- **confidence_method** : How to read confidence off the score distribution.
  One of `"1-2"` (gap between the top-1 and top-2 scores, default), `"max"`
  (the single highest score), or `"std"` (standard deviation of the scores).
- **confidence_threshold** : Absolute confidence below which a query abstains.
  When given, it takes precedence over `abstention_rate`.
- **abstention_rate** : Fraction of the batch to abstain on when no absolute
  threshold is supplied. The least-confident queries are dropped first, mirroring
  the paper's abstention-rate protocol. Default is `0.1`.
- **reverse** : If True, the lower the score, the better. Default is False.

## **Example config.yaml**

```yaml
modules:
  - module_type: abstention_filter
    confidence_method: "1-2"
    abstention_rate: 0.1
```
