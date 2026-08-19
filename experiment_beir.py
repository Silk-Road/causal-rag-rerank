# -*- coding: utf-8 -*-
"""
BEIR 公开基准定量评测：因果重排 vs 相似度基线
==============================================

数据集：SciFact / NFCorpus / ArguAna（BEIR, Thakur et al. 2021）
方法：
  baseline   : s_sim = cos(E(q), E(d))，bge-m3 dense（CPU）
  ours       : s_c（语义吸收版 A/B，tau=0.6；kw()=TF-IDF 词级，英文分词）
  hybrid     : 0.5*minmax(s_sim) + 0.5*minmax(s_c)
评测协议：对 baseline 的 top-20 候选重排，20 名之后保持基线顺序；
          指标 nDCG@10（ graded ）、P@5、MRR@10（二值相关：qrels>=1）。
分层分析：按查询与 top-10 候选的关键词重叠强度（|A_exact|/|Kq| 的均值）中位数切分，
          分别报告高重叠（关键词堆砌风险高）与低重叠子集上的 nDCG@10。
结果增量写入 beir_cache/beir_results.json。
"""

import os
import re
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "beir_data")
CACHE_DIR = os.path.join(BASE, "beir_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

EMBEDDING_PATH = os.environ.get("EMBEDDING_PATH", "BAAI/bge-m3")
DATASETS = ["scifact", "nfcorpus", "arguana"]
TOP_K = 20          # 重排窗口
TAU = 0.6           # 语义吸收阈值（与诊断实验一致，事先固定）
TOP_M_DOC = 15
TOP_M_QUERY = 10
BATCH = 32


def en_tokenizer(s):
    return [w for w in re.findall(r"[a-zA-Z]+", s.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS]


def load_dataset(ds):
    import csv
    corpus, corpus_ids = [], []
    with open(os.path.join(DATA_DIR, ds, "corpus.jsonl")) as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                corpus_ids.append(o["_id"])
                corpus.append((o.get("title", "") + " " + o.get("text", "")).strip())
    queries, query_ids = {}, []
    with open(os.path.join(DATA_DIR, ds, "queries.jsonl")) as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                queries[o["_id"]] = o["text"]
    qrels = {}
    qrels_path = os.path.join(DATA_DIR, ds, "qrels", "test.tsv")
    with open(qrels_path) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 3:
                qid, did, rel = row[0], row[1], int(row[2])
                if qid in queries:
                    qrels.setdefault(qid, {})[did] = rel
    query_ids = list(qrels.keys())
    print(f"[{ds}] docs={len(corpus)} queries(with qrels)={len(query_ids)}")
    return corpus_ids, corpus, query_ids, queries, qrels


def encode_with_cache(emb, ds, corpus_ids, corpus):
    cache = os.path.join(CACHE_DIR, f"{ds}_emb.npy")
    ids_cache = os.path.join(CACHE_DIR, f"{ds}_ids.json")
    if os.path.exists(cache):
        saved_ids = json.load(open(ids_cache))
        if saved_ids == corpus_ids:
            return np.load(cache)
    t0 = time.time()
    vecs = emb.encode(corpus, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs)
    np.save(cache, vecs)
    json.dump(corpus_ids, open(ids_cache, "w"))
    print(f"[{ds}] corpus encoded {vecs.shape} in {time.time()-t0:.0f}s")
    return vecs


def dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))


def metrics_for_run(rankings, qrels, corpus_index, return_per_query=False):
    """rankings: {qid: [docid,...]}，计算 nDCG@10, P@5, MRR@10"""
    ndcgs, p5s, mrrs = [], [], []
    per_q = {}
    for qid, ranked in rankings.items():
        rel = qrels[qid]
        gains = [rel.get(d, 0) for d in ranked[:10]]
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = dcg(ideal)
        nd = dcg(gains) / idcg if idcg > 0 else 0.0
        ndcgs.append(nd)
        per_q[qid] = nd
        top5 = set(ranked[:5])
        p5s.append(sum(1 for d in top5 if rel.get(d, 0) >= 1) / 5.0)
        mrr = 0.0
        for i, d in enumerate(ranked[:10]):
            if rel.get(d, 0) >= 1:
                mrr = 1.0 / (i + 1)
                break
        mrrs.append(mrr)
    if return_per_query:
        return float(np.mean(ndcgs)), float(np.mean(p5s)), float(np.mean(mrrs)), per_q
    return float(np.mean(ndcgs)), float(np.mean(p5s)), float(np.mean(mrrs))


def minmax(x):
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def main():
    print("加载 bge-m3 (CPU) ...")
    emb = SentenceTransformer(EMBEDDING_PATH, device="cpu")
    emb.max_seq_length = 512  # BEIR 文档较短，512 足够且更快

    results_path = os.path.join(CACHE_DIR, "beir_results.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}

    for ds in DATASETS:
        if ds in results:
            print(f"[{ds}] 已有结果，跳过")
            continue
        t_start = time.time()
        corpus_ids, corpus, query_ids, queries, qrels = load_dataset(ds)
        cidx = {d: i for i, d in enumerate(corpus_ids)}
        doc_vecs = encode_with_cache(emb, ds, corpus_ids, corpus)

        # 语料级 TF-IDF（用于 kw()）
        vec = TfidfVectorizer(tokenizer=en_tokenizer, token_pattern=None)
        X = vec.fit_transform(corpus)
        terms = np.array(vec.get_feature_names_out())

        # 查询向量化
        q_texts = [queries[q] for q in query_ids]
        q_vecs = np.asarray(emb.encode(q_texts, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False))

        # 查询 TF-IDF（用语料 idf）
        Q = vec.transform(q_texts)

        term_vec_cache = {}

        def sparse_topk(row, k):
            """稀疏行中取权重最大的k个 (term, weight)，避免 densify 整个词表"""
            if row.nnz == 0:
                return []
            data, indices = row.data, row.indices
            kk = min(k, len(data))
            top = np.argpartition(-data, kk - 1)[:kk]
            top = top[np.argsort(-data[top])]
            return [(terms[indices[j]], float(data[j])) for j in top]

        rankings_base, rankings_ours, rankings_hyb, rankings_fb = {}, {}, {}, {}
        overlap_strength = {}  # qid -> 关键词重叠强度（用于分层）
        empty_frac = []        # 每个查询 top-20 中 B 为空的比例

        for qi, qid in enumerate(query_ids):
            if qi % 50 == 0:
                print(f"[{ds}] query {qi}/{len(query_ids)}, terms cached={len(term_vec_cache)}, elapsed={time.time()-t_start:.0f}s", flush=True)
            sims = doc_vecs @ q_vecs[qi]
            order = np.argsort(-sims)
            cand = order[:TOP_K]
            rest = order[TOP_K:]

            # kw 提取（查询）
            Kq = [t for t, _ in sparse_topk(Q[qi], TOP_M_QUERY)]
            if not Kq:
                # 查询无关键词时退化为基线
                rankings_base[qid] = [corpus_ids[i] for i in order]
                rankings_ours[qid] = rankings_base[qid]
                rankings_hyb[qid] = rankings_base[qid]
                rankings_fb[qid] = rankings_base[qid]
                overlap_strength[qid] = 0.0
                continue

            # kw 提取（候选文档），并收集本查询全部词项
            cand_Kd = []
            needed = set(Kq)
            for di in cand:
                Kd = sparse_topk(X[di], TOP_M_DOC)
                cand_Kd.append(Kd)
                needed.update(t for t, _ in Kd)

            # 批量编码未缓存词项（每个查询至多一次encode调用）
            new_terms = [t for t in needed if t not in term_vec_cache]
            if new_terms:
                vs = emb.encode(new_terms, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                for t, v in zip(new_terms, vs):
                    term_vec_cache[t] = v
            kq_vecs = np.array([term_vec_cache[t] for t in Kq])

            s_c = np.zeros(TOP_K)
            empty_mask = np.zeros(TOP_K, dtype=bool)
            overlaps = []
            for ci, Kd in enumerate(cand_Kd):
                overlaps.append(len(set(t for t, _ in Kd) & set(Kq)) / max(len(Kq), 1))
                B_terms, B_w = [], []
                for t, w in Kd:
                    if t in Kq:
                        continue
                    tv = term_vec_cache[t]
                    if float((kq_vecs @ tv).max()) < TAU:
                        B_terms.append(t)
                        B_w.append(w)
                if not B_terms:
                    s_c[ci] = 0.0
                    empty_mask[ci] = True
                    continue
                V = np.array([term_vec_cache[t] for t in B_terms])
                w = np.array(B_w)
                v_B = (V * w[:, None]).sum(axis=0) / w.sum()
                v_B = v_B / (np.linalg.norm(v_B) + 1e-12)
                s_c[ci] = float(v_B @ q_vecs[qi])
            overlap_strength[qid] = float(np.mean(overlaps))
            empty_frac.append(float(empty_mask.mean()))

            s_sim_cand = sims[cand]
            ord_ours = cand[np.argsort(-s_c)]
            s_hyb = 0.5 * minmax(s_sim_cand) + 0.5 * minmax(s_c)
            ord_hyb = cand[np.argsort(-s_hyb)]
            # ours_fb：B为空的候选回退到 s_sim 分数（post-hoc 机制分析变体）
            s_c_fb = s_c.copy()
            s_c_fb[empty_mask] = s_sim_cand[empty_mask]
            ord_fb = cand[np.argsort(-s_c_fb)]
            rankings_base[qid] = [corpus_ids[i] for i in order]
            rankings_ours[qid] = [corpus_ids[i] for i in np.concatenate([ord_ours, rest])]
            rankings_hyb[qid] = [corpus_ids[i] for i in np.concatenate([ord_hyb, rest])]
            rankings_fb[qid] = [corpus_ids[i] for i in np.concatenate([ord_fb, rest])]

        # 指标（同时导出逐查询 nDCG@10，供门控 bootstrap 分析）
        mb_nd, mb_p5, mb_mrr, pq_base = metrics_for_run(rankings_base, qrels, cidx, return_per_query=True)
        mo_nd, mo_p5, mo_mrr, pq_ours = metrics_for_run(rankings_ours, qrels, cidx, return_per_query=True)
        mh_nd, mh_p5, mh_mrr, pq_hyb = metrics_for_run(rankings_hyb, qrels, cidx, return_per_query=True)
        mb, mo, mh = (mb_nd, mb_p5, mb_mrr), (mo_nd, mo_p5, mo_mrr), (mh_nd, mh_p5, mh_mrr)
        mf = metrics_for_run(rankings_fb, qrels, cidx)
        mean_empty = float(np.mean(empty_frac)) if empty_frac else 0.0
        json.dump({"baseline": pq_base, "ours": pq_ours, "hybrid": pq_hyb},
                  open(os.path.join(CACHE_DIR, f"{ds}_perquery.json"), "w"))

        # 分层分析：按关键词重叠强度中位数切分
        med = np.median(list(overlap_strength.values()))
        high = [q for q in query_ids if overlap_strength[q] >= med]
        low = [q for q in query_ids if overlap_strength[q] < med]
        sub = {}
        for name, subset in [("high_overlap", high), ("low_overlap", low)]:
            sub_qrels = {q: qrels[q] for q in subset}
            sub[name] = {
                "n": len(subset),
                "baseline_ndcg10": metrics_for_run({q: rankings_base[q] for q in subset}, sub_qrels, cidx)[0],
                "ours_ndcg10": metrics_for_run({q: rankings_ours[q] for q in subset}, sub_qrels, cidx)[0],
                "hybrid_ndcg10": metrics_for_run({q: rankings_hyb[q] for q in subset}, sub_qrels, cidx)[0],
            }

        results[ds] = {
            "n_docs": len(corpus), "n_queries": len(query_ids),
            "baseline": {"ndcg10": mb[0], "p5": mb[1], "mrr10": mb[2]},
            "ours": {"ndcg10": mo[0], "p5": mo[1], "mrr10": mo[2]},
            "hybrid": {"ndcg10": mh[0], "p5": mh[1], "mrr10": mh[2]},
            "ours_fb": {"ndcg10": mf[0], "p5": mf[1], "mrr10": mf[2]},
            "empty_B_fraction": mean_empty,
            "subsets": sub,
            "elapsed_s": round(time.time() - t_start),
        }
        json.dump(results, open(results_path, "w"), indent=2)
        print(f"[{ds}] DONE in {time.time()-t_start:.0f}s -> baseline nDCG@10={mb[0]:.4f}, ours={mo[0]:.4f}, hybrid={mh[0]:.4f}, ours_fb={mf[0]:.4f}, emptyB={mean_empty:.2f}", flush=True)

    print("\n========== 汇总 ==========")
    for ds, r in results.items():
        print(f"{ds} (docs={r['n_docs']}, queries={r['n_queries']}):")
        print(f"  nDCG@10: baseline {r['baseline']['ndcg10']:.4f} | ours {r['ours']['ndcg10']:.4f} | hybrid {r['hybrid']['ndcg10']:.4f} | ours_fb {r['ours_fb']['ndcg10']:.4f}")
        print(f"  P@5    : baseline {r['baseline']['p5']:.4f} | ours {r['ours']['p5']:.4f} | hybrid {r['hybrid']['p5']:.4f} | ours_fb {r['ours_fb']['p5']:.4f}")
        print(f"  MRR@10 : baseline {r['baseline']['mrr10']:.4f} | ours {r['ours']['mrr10']:.4f} | hybrid {r['hybrid']['mrr10']:.4f} | ours_fb {r['ours_fb']['mrr10']:.4f}")
        print(f"  empty-B fraction in top-20: {r['empty_B_fraction']:.3f}")
        for sub_name, s in r["subsets"].items():
            print(f"  {sub_name} (n={s['n']}): baseline {s['baseline_ndcg10']:.4f} | ours {s['ours_ndcg10']:.4f} | hybrid {s['hybrid_ndcg10']:.4f}")


if __name__ == "__main__":
    main()
