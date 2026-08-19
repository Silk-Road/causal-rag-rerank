# -*- coding: utf-8 -*-
"""
Cross-encoder 重排器（bge-reranker-v2-m3）对比实验
==================================================

实验证明：强神经重排器不能解决关键词堆砌问题

方法对比（同一 top-20 重排窗口协议，20 名之后保持基线顺序）：
  baseline : bge-m3 相似度排序
  reranker : bge-reranker-v2-m3 cross-encoder 打分排序
  ours     : 因果重排 s_c（语义吸收版，τ=0.6）—— 诊断语料部分复算
  hybrid   : 0.5*minmax(s_sim)+0.5*minmax(s_c)

评测：
  Part A: 诊断语料 8 主题（目标文档/干扰文档排名）
  Part B: BEIR 三数据集（nDCG@10, P@5, MRR@10；ours/hybrid 复用 beir_cache 逐查询结果）
"""

import os
import re
import json
import time
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE, "beir_cache")
EMBEDDING_PATH = os.environ.get("EMBEDDING_PATH", "BAAI/bge-m3")
RERANKER_PATH = os.environ.get("RERANKER_PATH", "BAAI/bge-reranker-v2-m3")
TOP_K = 20


def minmax(x):
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))


def metrics_from_rankings(rankings, qrels):
    ndcgs, p5s, mrrs = [], [], []
    for qid, ranked in rankings.items():
        rel = qrels[qid]
        gains = [rel.get(d, 0) for d in ranked[:10]]
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = dcg(ideal)
        ndcgs.append(dcg(gains) / idcg if idcg > 0 else 0.0)
        top5 = set(ranked[:5])
        p5s.append(sum(1 for d in top5 if rel.get(d, 0) >= 1) / 5.0)
        mrr = 0.0
        for i, d in enumerate(ranked[:10]):
            if rel.get(d, 0) >= 1:
                mrr = 1.0 / (i + 1)
                break
        mrrs.append(mrr)
    return float(np.mean(ndcgs)), float(np.mean(p5s)), float(np.mean(mrrs))


def main():
    from experiment_causal_rerank import DOCS, QUERIES, ALL_THEMES, EN_THEMES, zh_tokenizer
    import experiment_beir as E

    print("加载 bge-m3 (CPU) 与 bge-reranker-v2-m3 (MPS) ...")
    emb = SentenceTransformer(EMBEDDING_PATH, device="cpu")
    emb.max_seq_length = 512
    reranker = CrossEncoder(RERANKER_PATH, device="mps", max_length=512)

    # ================= Part A: 诊断语料 =================
    print("\n" + "=" * 96)
    print("Part A: 诊断语料（8 主题）")
    diag = {}
    for theme in ALL_THEMES:
        docs = [d for d in DOCS if d[0] == theme]
        titles = [d[2] for d in docs]
        texts = [d[3] for d in docs]
        roles = [d[4] for d in docs]
        query = QUERIES[theme]

        # baseline
        vecs = emb.encode(texts + [query], normalize_embeddings=True, show_progress_bar=False)
        s_sim = np.array(vecs[:-1]) @ vecs[-1]
        rank_base = {i: r + 1 for r, i in enumerate(np.argsort(-s_sim))}

        # reranker
        pairs = [(query, t) for t in texts]
        s_rr = np.array(reranker.predict(pairs, show_progress_bar=False))
        rank_rr = {i: r + 1 for r, i in enumerate(np.argsort(-s_rr))}

        tgt = roles.index("target")
        stuff = [i for i in range(len(docs)) if roles[i] == "stuffing"]
        diag[theme] = {
            "target_rank_baseline": rank_base[tgt],
            "target_rank_reranker": rank_rr[tgt],
            "stuffing_ranks_baseline": sorted(rank_base[i] for i in stuff),
            "stuffing_ranks_reranker": sorted(rank_rr[i] for i in stuff),
        }
        print("{} | target: baseline #{} → reranker #{} | stuffing: baseline {} → reranker {}".format(
            theme, rank_base[tgt], rank_rr[tgt],
            sorted(rank_base[i] for i in stuff), sorted(rank_rr[i] for i in stuff)))

    # 与 ours/hybrid 的历史结果合并（diagnostic_ranks.json）
    dr_path = os.path.join(BASE, "diagnostic_ranks.json")
    if os.path.exists(dr_path):
        dr = json.load(open(dr_path))
        for theme in ALL_THEMES:
            if theme in dr:
                diag[theme]["target_rank_ours"] = dr[theme]["rank_ours_v2"]
                diag[theme]["target_rank_hybrid"] = dr[theme]["rank_hybrid"]
                diag[theme]["stuffing_ranks_ours"] = dr[theme]["stuffing_ranks_ours_v2"]

    # ================= Part B: BEIR =================
    print("\n" + "=" * 96)
    print("Part B: BEIR（reranker 重排 top-20）")
    beir = {}
    for ds in ["scifact", "nfcorpus", "arguana"]:
        t0 = time.time()
        corpus_ids, corpus, query_ids, queries, qrels = E.load_dataset(ds)
        doc_vecs = np.load(os.path.join(CACHE_DIR, f"{ds}_emb.npy"))
        q_vecs = np.asarray(emb.encode([queries[q] for q in query_ids],
                                       batch_size=32, normalize_embeddings=True, show_progress_bar=False))
        rankings_rr = {}
        for qi, qid in enumerate(query_ids):
            if qi % 200 == 0:
                print(f"[{ds}] query {qi}/{len(query_ids)} elapsed={time.time()-t0:.0f}s", flush=True)
            sims = doc_vecs @ q_vecs[qi]
            order = np.argsort(-sims)
            cand, rest = order[:TOP_K], order[TOP_K:]
            pairs = [(queries[qid], corpus[i]) for i in cand]
            s_rr = np.array(reranker.predict(pairs, show_progress_bar=False))
            ord_rr = cand[np.argsort(-s_rr)]
            rankings_rr[qid] = [corpus_ids[i] for i in np.concatenate([ord_rr, rest])]
        m = metrics_from_rankings(rankings_rr, qrels)
        beir[ds] = {"ndcg10": m[0], "p5": m[1], "mrr10": m[2]}
        print(f"[{ds}] reranker nDCG@10={m[0]:.4f} P@5={m[1]:.4f} MRR@10={m[2]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    out = {"diagnostic": diag, "beir_reranker": beir}
    json.dump(out, open(os.path.join(BASE, "reranker_results.json"), "w"), ensure_ascii=False, indent=2)

    print("\n========== 汇总 ==========")
    print("诊断语料目标文档平均排名:")
    for m in ["baseline", "reranker", "ours", "hybrid"]:
        vals = [diag[t][f"target_rank_{m}"] for t in ALL_THEMES if f"target_rank_{m}" in diag[t]]
        print(f"  {m}: {np.mean(vals):.2f}  {vals}")
    print("BEIR reranker nDCG@10:", {k: round(v["ndcg10"], 4) for k, v in beir.items()})


if __name__ == "__main__":
    main()
