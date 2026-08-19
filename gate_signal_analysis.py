# -*- coding: utf-8 -*-
"""
门控统计量分析（论文 §4.6 的负发现）
====================================

验证三个廉价的逐查询、免标注统计量是否能区分"关键词堆砌场景"与"事实型场景"：
  1. 关键词重叠率：top-10候选与查询关键词集合的平均 |Kd∩Kq|/|Kq|
  2. A吸收率：top-10候选关键词权重中共享关键词所占比例（Σw_共享/Σw_全部）
  3. 分数间隙：相似度第1名与第2~10名均值的归一化差距（bge-m3 向量）

实测结论（论文 §4.6 已报告）：三个统计量在两种场景上的分布互相重叠，无法区分——
堆砌场景由"关键词驱动程度与真实相关性的关系"定义，无相关性判断则不可观测。
因此门控采用语料级离线校准（见 gate_analysis.py）。
"""

import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import experiment_beir as E
from experiment_causal_rerank import DOCS, QUERIES, zh_tokenizer


def topk_pairs(row, terms, k):
    if row.nnz == 0:
        return []
    d, ix = row.data, row.indices
    kk = min(k, len(d))
    top = np.argpartition(-d, kk - 1)[:kk]
    return [(terms[ix[j]], float(d[j])) for j in top]


def overlap_and_absorption(corpus, query_list, tokenizer):
    """统计量1和2（纯TF-IDF，无需向量模型）"""
    vec = TfidfVectorizer(tokenizer=tokenizer, token_pattern=None)
    X = vec.fit_transform(corpus)
    terms = np.array(vec.get_feature_names_out())
    Q = vec.transform(query_list)
    overlaps, absorptions = [], []
    for qi in range(len(query_list)):
        Kq = set(t for t, _ in topk_pairs(Q[qi], terms, 10))
        if not Kq:
            continue
        scores = np.asarray((X @ Q[qi].T).toarray()).ravel()
        cand = np.argsort(-scores)[:10]
        ovs, abs_ = [], []
        for di in cand:
            Kd = topk_pairs(X[di], terms, 15)
            ovs.append(len(set(t for t, _ in Kd) & Kq) / len(Kq))
            tot = sum(w for _, w in Kd)
            sha = sum(w for t, w in Kd if t in Kq)
            if tot > 0:
                abs_.append(sha / tot)
        overlaps.append(np.mean(ovs))
        absorptions.append(np.mean(abs_))
    return np.array(overlaps), np.array(absorptions)


def score_gaps(emb, doc_vecs, query_vecs):
    """统计量3：bge-m3 相似度 top-1 与 runner-up 的归一化间隙"""
    gaps = []
    for qi in range(len(query_vecs)):
        sims = doc_vecs @ query_vecs[qi]
        top = np.sort(sims)[::-1][:10]
        gaps.append((top[0] - top[1:].mean()) / (top[0] + 1e-9))
    return np.array(gaps)


def report(name, vals):
    print(f"  {name}: median={np.median(vals):.3f}, p25={np.percentile(vals,25):.3f}, p75={np.percentile(vals,75):.3f}")


def main():
    print("== 统计量1（关键词重叠率）与统计量2（A吸收率）==")
    for ds in ["scifact", "nfcorpus", "arguana"]:
        _, corpus, qids, queries, _ = E.load_dataset(ds)
        ov, ab = overlap_and_absorption(corpus, [queries[q] for q in qids], E.en_tokenizer)
        print(f"BEIR/{ds}:")
        report("重叠率", ov)
        report("吸收率", ab)
    for theme in ["t1", "t2", "t3"]:
        docs = [d for d in DOCS if d[0] == theme]
        tok = zh_tokenizer if theme != "t3" else E.en_tokenizer
        ov, ab = overlap_and_absorption([d[3] for d in docs], [QUERIES[theme]], tok)
        print(f"诊断/{theme}:")
        report("重叠率", ov)
        report("吸收率", ab)

    print("== 统计量3（分数间隙，需加载 bge-m3 与 scifact 缓存向量）==")
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(os.environ.get("EMBEDDING_PATH", "BAAI/bge-m3"), device="cpu")
    emb.max_seq_length = 512
    ids, corpus, qids, queries, _ = E.load_dataset("scifact")
    Dv = np.load("beir_cache/scifact_emb.npy")
    Qv = emb.encode([queries[q] for q in qids], normalize_embeddings=True, show_progress_bar=False)
    report("BEIR/scifact 分数间隙", score_gaps(emb, Dv, Qv))
    for theme in ["t1", "t2", "t3"]:
        docs = [d for d in DOCS if d[0] == theme]
        dv = emb.encode([d[3] for d in docs], normalize_embeddings=True, show_progress_bar=False)
        qv = emb.encode([QUERIES[theme]], normalize_embeddings=True, show_progress_bar=False)
        report(f"诊断/{theme} 分数间隙", score_gaps(emb, dv, qv))


if __name__ == "__main__":
    main()
