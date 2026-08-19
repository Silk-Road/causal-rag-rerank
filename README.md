# Causal-Attention Re-ranking for RAG Terminal Retrieval

Official code for the paper **"From Association to Causation: Improving Retrieval Precision of Retrieval-Augmented Generation via Causal Relations and an Attention Mechanism"** (preprint). The method is disclosed in Chinese Invention Patent Application No. **202410791744.3** (granted).

## Idea in one paragraph

Similarity-based retrieval captures only *association*: documents that repeat the query's keywords outrank documents that actually answer it — a failure mode that grows with the knowledge base. We model the terminal retrieval stage with a causal graph grounded in Reichenbach's common cause principle: the keywords shared by the query and a retrieved document form a latent common cause **A**; the document's residual keywords form a latent set **B** linking the document to the ideal output. Because a retrieved document is a collider (`A → d ← B`), retrieval itself opens an associational path between the query and **B**, which licenses a training-free, attention-style re-scoring rule:

```
A(d) = { t in K_d : t in K_q  or  max_u cos(E(t), E(u)) >= tau }     # shared + semantically absorbed
B(d) = K_d \ A(d)                                                    # residual keywords
v_B(d) = sum( lambda_t * E(t) ) / sum( lambda_t )                    # weighted centroid
s_c(d) = cos( E(q), v_B(d) )                                         # causal-attention score
```

The method appends to any existing RAG pipeline, adds no LLM calls, and needs no training. It is a **regime-specific guard**, not a universal ranking improvement — see the honest boundary evaluation below.

## Key results

| Setting | Baseline | CE reranker | Ours | Note |
|---|---|---|---|---|
| Real 471-doc enterprise KB (case study) | target at rank 6 | — | **top 3** | cross-border data-transfer query |
| Diagnostic corpus, 8 themes (mean target rank) | 2.88 | 2.63 | **1.25** | trained CE reranker does *not* fix stuffing |
| BEIR SciFact / NFCorpus / ArguAna (nDCG@10) | 0.64 / 0.32 / 0.40 | **0.72 / 0.34 / 0.47** | 0.16 / 0.14 / 0.21 | ours is *not* a general improvement |
| Corpus-level calibration gate | — | — | ≥95% correct regime decision | 30 labeled probes, bootstrap |

## Repository layout

```
rag_pipeline.py              # fully local RAG pipeline (Qwen3-4B + BGE-M3 + local translation)
test_translate.py            # unit test for the local translation module
experiment_causal_rerank.py  # controlled diagnostic experiment (8 themes, self-contained corpus)
experiment_beir.py           # BEIR benchmark evaluation (baseline / ours / hybrid / fallback)
experiment_reranker.py       # cross-encoder reranker comparison (bge-reranker-v2-m3)
gate_analysis.py             # corpus-level regime gating (bootstrap decision reliability)
gate_signal_analysis.py      # negative result: cheap query-level gate statistics fail
paper/                       # LaTeX sources + PDFs (English & Chinese)
```

## Quickstart

```bash
pip install -r requirements.txt
```

Models download automatically from HuggingFace on first run; to use local copies, set `LLM_PATH` / `EMBEDDING_PATH` / `RERANKER_PATH` to local directories.

**Run the local RAG pipeline** (put your own `.pdf`/`.docx`/`.txt` files into `./data` first):

```bash
python rag_pipeline.py
```

**Reproduce the diagnostic experiment** (self-contained, CPU-only is fine):

```bash
python experiment_causal_rerank.py
```

**Reproduce the BEIR evaluation** (downloads ~50MB of public datasets):

```bash
mkdir -p beir_data && cd beir_data
for ds in scifact nfcorpus arguana; do
  curl -LO "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$ds.zip"
  unzip -q "$ds.zip" && rm "$ds.zip"
done
cd ..
python experiment_beir.py        # ~35 min on a laptop CPU (embeddings cached in beir_cache/)
python experiment_reranker.py    # cross-encoder comparison
python gate_analysis.py          # regime-gating bootstrap analysis
python gate_signal_analysis.py   # the failed cheap gate statistics
```

## Citation

```bibtex
@misc{causalrag2026,
  title  = {From Association to Causation: Improving Retrieval Precision of
            Retrieval-Augmented Generation via Causal Relations and an Attention Mechanism},
  author = {Jing Liu and others},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License & patent note

Code is released under **Apache-2.0** (see `LICENSE`), copyright held by Hangzhou Innovation Institute, Beihang University and Hangzhou Qixin Zhiguang Technology Co., Ltd. The method is disclosed in Chinese Invention Patent Application No. 202410791744.3 (granted); the Apache-2.0 patent grant applies to contributions in this repository.
