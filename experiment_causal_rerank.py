# -*- coding: utf-8 -*-
"""
受控诊断实验：因果重排（Algorithm 1）vs 基线相似度排序 vs 混合插值
====================================================================

目的：复现论文关注的失效模式——知识库扩容后，"关键词堆砌"文档（高频包含查询关键词
但不含有效信息）在相似度排序中压过真正含有效信息的文档。

语料为人工构建的诊断性短文档（3 个主题，每主题含 1 篇目标文档、若干近相关文档、
若干关键词堆砌干扰文档、若干无关文档），仅用于机制验证，不构成效应量估计。

方法：
  baseline : s_sim = cos(E(q), E(d))，bge-m3 dense 向量
  ours     : s_c   = cos(E(q), v_B(d))，v_B 为残余关键词集合 B 的 TF-IDF 加权质心
             （kw() 实例化为 jieba 分词 + TF-IDF，论文中列出的可插拔实现之一）
  hybrid   : min-max 归一化后 s_sim 与 s_c 等权插值
"""

import os
import re
import json
import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer

EMBEDDING_PATH = os.environ.get("EMBEDDING_PATH", "BAAI/bge-m3")
TOP_M_DOC = 15   # 每篇文档提取的关键词数
TOP_M_QUERY = 10 # 查询提取的关键词数

# ============================================================
# 诊断语料（人工构建）：(theme, doc_id, title, text, role)
# role: target=真正含有效信息 / near=近相关 / stuffing=关键词堆砌干扰 / unrelated=无关
# ============================================================
DOCS = [
    # ---------- 主题1：数据出境安全评估 ----------
    ("t1", "t1_target", "信息安全技术 数据出境安全评估指南（节录）",
     "开展出境活动前，数据处理者应组织自评，形成风险自评报告，重点分析所涉信息的范围、敏感程度、"
     "接收方的保护能力与所在法域环境、合同条款的约束力、应急处置与责任追究机制；随后向省级网信部门"
     "提交申报材料，包括申报书、法律文件、自评报告等，受理后由专家进行评审并出具结论。",
     "target"),
    ("t1", "t1_near1", "数据出境安全评估办法（征求意见稿）",
     "数据处理者向境外提供在境内运营中收集产生的数据，应当按照本办法进行数据出境安全评估。"
     "办法规定了评估的适用情形、申报流程与监督管理要求，明确了重要数据的认定参考。",
     "near"),
    ("t1", "t1_near2", "个人信息和重要数据出境安全评估办法（征求意见稿）",
     "网络运营者向境外提供个人信息和重要数据，应当进行安全评估。评估重点关注出境的必要性、"
     "对个人权益的影响以及接收方的安全保障水平。",
     "near"),
    ("t1", "t1_stuff1", "《汽车采集数据处理安全指南》技术文件解读",
     "汽车数据出境安全管理是数据安全监管的重要组成部分。该指南围绕汽车数据的数据安全与出境评估"
     "作出规定：汽车数据出境前应开展数据安全评估，评估汽车数据出境的安全风险，确保数据出境安全。"
     "数据安全评估覆盖数据采集、数据存储与数据出境各环节，出境数据的安全评估结论应存档备查。",
     "stuffing"),
    ("t1", "t1_stuff2", "汽车数据安全管理若干规定（试行）解读",
     "规定要求汽车数据处理者落实数据安全责任，开展数据安全评估与数据出境安全管理。涉及数据出境的，"
     "应按规定通过数据出境安全评估；未通过数据安全评估的数据不得出境。数据出境安全评估工作由有关部门"
     "组织实施，汽车企业应配合提供数据安全评估所需材料。",
     "stuffing"),
    ("t1", "t1_unrel1", "中华人民共和国数据安全法（节选）",
     "国家建立数据分类分级保护制度，对关系国家安全、国民经济命脉的重要数据实行重点保护。"
     "任何组织、个人收集数据，应当采取合法、正当的方式。",
     "unrelated"),
    ("t1", "t1_unrel2", "网络安全审查办法（节选）",
     "关键信息基础设施运营者采购网络产品和服务，影响或可能影响国家安全的，应当进行网络安全审查。",
     "unrelated"),

    # ---------- 主题2：中医咳嗽 ----------
    ("t2", "t2_target", "咳嗽的中医辨证论治（节录）",
     "风寒袭肺者声重气急、痰稀色白，治宜疏风散寒、宣肺止咳，方用三拗汤合止嗽散；风热犯肺者咳频"
     "痰黏、咽痛口渴，治宜疏风清热、宣肺化痰，方用桑菊饮；痰湿蕴肺者咳声重浊、痰多胸闷，治宜燥湿"
     "化痰、理气止咳，方用二陈平胃散；阴虚肺燥者干咳少痰、咽干舌红，治宜养阴润肺，方用沙参麦冬汤。",
     "target"),
    ("t2", "t2_near1", "中医基础理论：肺系病证概述",
     "肺主气司呼吸，外合皮毛，开窍于鼻。外感六淫、内伤七情均可致肺失宣肃。肺系病证的辨治需"
     "分外感内伤、寒热虚实，审因论治。",
     "near"),
    ("t2", "t2_stuff1", "冬季咳嗽高发，专家提醒及时治疗合理用药",
     "近期咳嗽患者明显增多，如何治疗咳嗽、咳嗽该吃什么药成为市民关注的热点。专家提醒，咳嗽的治疗"
     "与用药备受关注，治疗咳嗽应选择合适药物，咳嗽患者用药需遵医嘱，咳嗽用药和治疗不可忽视。",
     "stuffing"),
    ("t2", "t2_stuff2", "某止咳糖浆市场营销分析报告",
     "止咳类药品市场规模持续扩大，咳嗽治疗药物竞争激烈。咳嗽用药市场、咳嗽治疗市场均保持增长，"
     "咳嗽药、治疗咳嗽的药、咳嗽中成药的销售额同比提升，咳嗽治疗与咳嗽药物市场前景广阔。",
     "stuffing"),
    ("t2", "t2_unrel1", "社区高血压随访管理规范（节选）",
     "对确诊高血压患者建立健康档案，每季度至少随访一次，测量血压并评估危险因素，指导生活方式干预。",
     "unrelated"),

    # ---------- 主题3：Wason 选择任务（英文） ----------
    ("t3", "t3_target", "Findings on the Wason selection task (excerpt)",
     "Across experiments, fewer than ten percent of participants selected the logically correct cards; "
     "performance improved markedly when the rule was framed as a social-contract or permission schema, "
     "a pattern attributed to matching bias and to pragmatic reasoning schemas rather than to formal logic.",
     "target"),
    ("t3", "t3_near1", "Dual-process theories of reasoning (excerpt)",
     "Dual-process accounts distinguish fast, intuitive Type 1 processes from slow, analytic Type 2 "
     "processes, and use this distinction to explain systematic errors in judgment and deduction.",
     "near"),
    ("t3", "t3_stuff1", "The psychology of reasoning: a popular overview",
     "The psychology of reasoning studies how human reasoning works. Reasoning experiments in psychology "
     "have long examined human reasoning and the psychology of experiments on reasoning. What did such "
     "psychology experiments find about reasoning? The psychology of reasoning remains a major field.",
     "stuffing"),
    ("t3", "t3_stuff2", "Experimental methods in cognitive science",
     "Experiments are central to the study of the mind. An experiment on human performance requires "
     "hypotheses about human behavior, and experiments about human reasoning about tasks must control "
     "for confounds; experiments find what experiments are designed to find about human tasks.",
     "stuffing"),
    ("t3", "t3_unrel1", "A brief history of cognitive psychology departments",
     "The first psychological laboratories were established in the late nineteenth century, and the "
     "cognitive revolution of the 1950s reshaped departments across Europe and North America.",
     "unrelated"),

    # ---------- 主题4：大模型预训练数据清洗 ----------
    ("t4", "t4_target", "大模型预训练数据工程实践（节录）",
     "语料上线前依次经过规则过滤（去HTML标签、去乱码）、质量分类器打分、MinHash与LSH近似去重、"
     "以及个人敏感信息识别与脱敏；每个环节需要抽样人工复核，并记录各环节留存率以便回溯。",
     "target"),
    ("t4", "t4_near1", "数据工程概述",
     "数据工程关注数据的采集、存储、加工与治理，为下游分析与建模提供高质量输入。",
     "near"),
    ("t4", "t4_stuff1", "大模型赛道融资持续升温，预训练数据受关注",
     "多家大模型公司完成新一轮融资。大模型预训练需要海量数据，预训练数据的重要性凸显，"
     "大模型预训练数据清洗成为行业热点，数据清洗与大模型预训练数据服务前景广阔。",
     "stuffing"),
    ("t4", "t4_stuff2", "某数据标注与清洗平台产品发布会",
     "该平台提供数据清洗、数据标注一站式服务，支持大模型预训练数据清洗。预训练数据清洗、"
     "数据去重、数据过滤均可在线完成，大模型数据清洗效率提升显著。",
     "stuffing"),
    ("t4", "t4_unrel1", "数据库索引优化手记",
     "对慢查询应首先检查执行计划，确认是否命中索引；联合索引遵循最左前缀原则。",
     "unrelated"),

    # ---------- 主题5：个人信息保护影响评估 ----------
    ("t5", "t5_target", "个人信息保护影响评估操作指引（节录）",
     "开展评估时，先映射全部处理活动并登记数据流向，再逐项识别对个人权益的风险，对照法律要求"
     "做合规差距分析，形成整改清单与残余风险说明，最后出具评估报告并由责任人签章存档。",
     "target"),
    ("t5", "t5_near1", "个人信息保护法概述",
     "法律确立了告知同意、最小必要、目的限定等原则，并规定了敏感个人信息的特别保护要求。",
     "near"),
    ("t5", "t5_stuff1", "个人信息保护再掀热议，评估成合规焦点",
     "个人信息保护持续受到关注，如何开展评估、个人信息保护影响评估如何落地成为热点。评估"
     "个人信息保护水平、做好个人信息保护评估，是企业合规的重点，个人信息保护评估不容忽视。",
     "stuffing"),
    ("t5", "t5_stuff2", "隐私计算平台白皮书（营销版）",
     "平台支持个人信息保护评估、数据安全评估与合规评估，一站式完成个人信息保护影响评估；"
     "评估模板内置个人信息保护要点，评估报告一键生成。",
     "stuffing"),
    ("t5", "t5_unrel1", "等级保护2.0实施简介",
     "等级保护2.0将定级、备案、建设整改、等级测评和监督检查作为主要实施环节。",
     "unrelated"),

    # ---------- 主题6：ColBERT 迟交互（英文） ----------
    ("t6", "t6_target", "ColBERT late interaction explained (excerpt)",
     "Each document token is encoded into a contextualized vector; at query time the score is computed "
     "as a sum of MaxSim operations between query-token and document-token vectors, delaying the "
     "interaction until after encoding so that document vectors can be precomputed and indexed.",
     "target"),
    ("t6", "t6_near1", "Neural ranking models: a short overview",
     "Neural rankers fall into representation-based and interaction-based families, trading off "
     "precomputability against fine-grained token interactions.",
     "near"),
    ("t6", "t6_stuff1", "ColBERT late interaction: a beginner tutorial",
     "ColBERT uses late interaction. Late interaction lets ColBERT score documents with token-level "
     "matching; the late interaction score of ColBERT sums similarities. How does ColBERT late "
     "interaction score documents? By late interaction scoring, ColBERT scores documents efficiently.",
     "stuffing"),
    ("t6", "t6_stuff2", "Why our vector search beats keyword search",
     "Keyword search scores documents by exact matches while vectors score documents by meaning. "
     "To score documents well you must score documents semantically; scoring documents with vectors "
     "improves how documents are scored in search applications.",
     "stuffing"),
    ("t6", "t6_unrel1", "A note on BM25's history",
     "BM25 descends from the probabilistic retrieval model developed at City University London and "
     "remains a strong lexical baseline decades later.",
     "unrelated"),

    # ---------- 主题7：中医治疗失眠 ----------
    ("t7", "t7_target", "不寐的中医辨证论治（节录）",
     "心脾两虚者多梦易醒、心悸健忘，治宜补益心脾，方用归脾汤；肝郁化火者急躁易怒、口苦目赤，"
     "治宜疏肝泻火，方用龙胆泻肝汤；心肾不交者心烦失眠、腰膝酸软，治宜交通心肾，方用交泰丸合"
     "黄连阿胶汤；痰热扰心者胸闷脘痞、苔黄腻，治宜清热化痰，方用黄连温胆汤。",
     "target"),
    ("t7", "t7_near1", "中医神志病概述",
     "神志病多与心、肝、脾、肾相关，辨治首重脏腑虚实与痰火扰神之机。",
     "near"),
    ("t7", "t7_stuff1", "长期失眠危害大，及时治疗合理用药受关注",
     "失眠如何治疗、失眠该用什么药是患者最关心的问题。专家提醒，治疗失眠要及时，失眠用药要"
     "规范，失眠的治疗与用药问题不容忽视，长期失眠患者更应重视治疗用药。",
     "stuffing"),
    ("t7", "t7_stuff2", "助眠产品市场分析报告",
     "助眠与失眠治疗相关市场快速增长，失眠用药、失眠治疗仪、助眠食品销售额上升，失眠治疗"
     "和失眠用药市场前景被广泛看好。",
     "stuffing"),
    ("t7", "t7_unrel1", "四季养生要点",
     "春养肝、夏养心、秋养肺、冬养肾，起居有常、饮食有节是养生基础。",
     "unrelated"),

    # ---------- 主题8：SPLADE 正则化（英文） ----------
    ("t8", "t8_target", "SPLADE's sparsity mechanism (excerpt)",
     "SPLADE applies a FLOPS-style regularizer during training, penalizing the expected number of "
     "non-zero term activations over queries and documents; combined with log-saturation on term "
     "weights, this yields highly sparse lexical representations that fit inverted indexes.",
     "target"),
    ("t8", "t8_near1", "Learned sparse retrieval: an overview",
     "Learned sparse models expand and reweight terms with neural networks while retaining the "
     "efficiency of inverted-index retrieval.",
     "near"),
    ("t8", "t8_stuff1", "SPLADE and sparse retrieval FAQ",
     "What regularization does SPLADE use? SPLADE uses regularization for sparse representations; "
     "the SPLADE regularization makes representations sparse. Sparse regularization in SPLADE is "
     "why SPLADE is sparse, and SPLADE's sparse regularization is widely cited.",
     "stuffing"),
    ("t8", "t8_stuff2", "Model compression roundup: pruning, sparsity, regularization",
     "Pruning induces sparsity, regularization controls sparsity, and sparsity from regularization "
     "compresses models; regularization-based sparsity and sparse regularization methods keep "
     "representations sparse and efficient.",
     "stuffing"),
    ("t8", "t8_unrel1", "Quantization for efficient inference",
     "Post-training quantization maps weights to low-bit integers, reducing memory bandwidth at "
     "the cost of a small accuracy loss.",
     "unrelated"),
]

QUERIES = {
    "t1": "数据出境的安全如何评估？",
    "t2": "按照中医的理论，不停咳嗽该如何治疗和用药？",
    "t3": "What did experiments with the Wason selection task find about human reasoning?",
    "t4": "大模型预训练数据如何清洗和去重？",
    "t5": "个人信息保护影响评估（PIA）该如何开展？",
    "t6": "How does ColBERT's late interaction mechanism score documents?",
    "t7": "中医治疗失眠应如何辨证用药？",
    "t8": "What regularization does SPLADE use to produce sparse representations?",
}

THEME_NAMES = {
    "t1": "主题1：数据出境安全评估",
    "t2": "主题2：中医咳嗽辨证",
    "t3": "主题3：Wason选择任务（英文）",
    "t4": "主题4：大模型预训练数据清洗",
    "t5": "主题5：个人信息保护影响评估",
    "t6": "主题6：ColBERT迟交互（英文）",
    "t7": "主题7：中医失眠辨证",
    "t8": "主题8：SPLADE正则化（英文）",
}

ALL_THEMES = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"]
EN_THEMES = {"t3", "t6", "t8"}


def zh_tokenizer(s):
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 and not re.fullmatch(r"[\W_]+", w)]


def en_tokenizer(s):
    return [w for w in re.findall(r"[a-zA-Z]+", s.lower()) if len(w) > 2 and w not in ENGLISH_STOP_WORDS]


def extract_kw_tfidf(texts, tokenizer, top_m):
    """对texts提取TF-IDF关键词，返回 [{term: weight}, ...]（按权重排序取top_m）"""
    vec = TfidfVectorizer(tokenizer=tokenizer, token_pattern=None)
    X = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    out = []
    for i in range(X.shape[0]):
        row = X[i].toarray()[0]
        idx = np.argsort(row)[-top_m:][::-1]
        idx = [j for j in idx if row[j] > 0]
        out.append({terms[j]: float(row[j]) for j in idx})
    return out


def minmax(x):
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def main():
    print("加载 bge-m3 (CPU) ...")
    emb = SentenceTransformer(EMBEDDING_PATH, device="cpu")
    emb.max_seq_length = 8192

    results = {}
    for theme in ALL_THEMES:
        docs = [d for d in DOCS if d[0] == theme]
        titles = [d[2] for d in docs]
        texts = [d[3] for d in docs]
        roles = [d[4] for d in docs]
        query = QUERIES[theme]
        tokenizer = zh_tokenizer if theme not in EN_THEMES else en_tokenizer

        # 向量化
        all_vecs = emb.encode(texts + [query], normalize_embeddings=True, show_progress_bar=False)
        doc_vecs, q_vec = np.array(all_vecs[:-1]), np.array(all_vecs[-1])

        # baseline: s_sim
        s_sim = doc_vecs @ q_vec

        # ours-v1（精确匹配A/B）: s_c（TF-IDF关键词 → A/B → v_B）
        kw_docs = extract_kw_tfidf(texts, tokenizer, TOP_M_DOC)
        kw_q = extract_kw_tfidf([query] + texts, tokenizer, TOP_M_QUERY + len(texts))[0]  # 用全文背景计算idf
        Kq = set(kw_q.keys())
        # 收集所有候选词项，统一向量化（供v1/v2共用）
        all_terms = set(t for kd in kw_docs for t in kd) | Kq
        term_vecs = {}
        if all_terms:
            tv = emb.encode(sorted(all_terms), normalize_embeddings=True, show_progress_bar=False)
            term_vecs = {t: v for t, v in zip(sorted(all_terms), tv)}

        def causal_score(B_sets, B_weights):
            s = []
            for terms, weights in zip(B_sets, B_weights):
                if not terms:
                    s.append(0.0)
                    continue
                V = np.array([term_vecs[t] for t in terms])
                w = np.array(weights)
                v_B = (V * w[:, None]).sum(axis=0) / w.sum()
                v_B = v_B / (np.linalg.norm(v_B) + 1e-12)
                s.append(float(v_B @ q_vec))
            return np.array(s)

        B_sets_v1 = [[t for t in kd if t not in Kq] for kd in kw_docs]
        B_w_v1 = [[kd[t] for t in kd if t not in Kq] for kd in kw_docs]
        s_c = causal_score(B_sets_v1, B_w_v1)

        # ours-v2（语义吸收A/B）：文档关键词与任一查询关键词余弦>=TAU时并入A，残余为B
        TAU = 0.6
        kq_vecs = np.array([term_vecs[t] for t in Kq]) if Kq else np.zeros((1, doc_vecs.shape[1]))
        B_sets_v2, B_w_v2 = [], []
        for kd in kw_docs:
            Bt, Bw = [], []
            for t, w in kd.items():
                if t in Kq:
                    continue
                sim_to_kq = float((kq_vecs @ term_vecs[t]).max()) if len(Kq) else 0.0
                if sim_to_kq < TAU:
                    Bt.append(t)
                    Bw.append(w)
            B_sets_v2.append(Bt)
            B_w_v2.append(Bw)
        s_c2 = causal_score(B_sets_v2, B_w_v2)

        # hybrid: min-max 归一化后等权（基于v2语义版）
        s_hyb = 0.5 * minmax(s_sim) + 0.5 * minmax(s_c2)

        # 输出排序表
        print("\n" + "=" * 108)
        print(THEME_NAMES[theme], " | 查询:", query)
        print("-" * 108)
        print("{:<2} {:<9} {:<46} {:>8} {:>8} {:>8} {:>8}".format(
            "", "role", "title", "baseline", "ours-v1", "ours-v2", "hybrid"))
        order_base = np.argsort(-s_sim)
        order_ours = np.argsort(-s_c)
        order_ours2 = np.argsort(-s_c2)
        order_hyb = np.argsort(-s_hyb)
        rank_base = {i: r + 1 for r, i in enumerate(order_base)}
        rank_ours = {i: r + 1 for r, i in enumerate(order_ours)}
        rank_ours2 = {i: r + 1 for r, i in enumerate(order_ours2)}
        rank_hyb = {i: r + 1 for r, i in enumerate(order_hyb)}
        for i in range(len(docs)):
            mark = "★" if roles[i] == "target" else ("×" if roles[i] == "stuffing" else " ")
            print("{} {:<9} {:<46} {:>8} {:>8} {:>8} {:>8}".format(
                mark, roles[i], titles[i][:44], rank_base[i], rank_ours[i], rank_ours2[i], rank_hyb[i]))
        tgt = roles.index("target")
        results[theme] = {
            "query": query,
            "target_title": titles[tgt],
            "rank_baseline": rank_base[tgt],
            "rank_ours_v1": rank_ours[tgt],
            "rank_ours_v2": rank_ours2[tgt],
            "rank_hybrid": rank_hyb[tgt],
            "stuffing_ranks_baseline": sorted(rank_base[i] for i in range(len(docs)) if roles[i] == "stuffing"),
            "stuffing_ranks_ours_v1": sorted(rank_ours[i] for i in range(len(docs)) if roles[i] == "stuffing"),
            "stuffing_ranks_ours_v2": sorted(rank_ours2[i] for i in range(len(docs)) if roles[i] == "stuffing"),
        }

    print("\n" + "=" * 100)
    print("汇总：目标文档排名（越小越好）")
    for theme, r in results.items():
        print("{} | target《{}》".format(THEME_NAMES[theme], r["target_title"][:20]))
        print("   目标文档排名: baseline #{} → ours-v1 #{} → ours-v2 #{} → hybrid #{}".format(
            r["rank_baseline"], r["rank_ours_v1"], r["rank_ours_v2"], r["rank_hybrid"]))
        print("   干扰文档排名: baseline {} → ours-v1 {} → ours-v2 {}".format(
            r["stuffing_ranks_baseline"], r["stuffing_ranks_ours_v1"], r["stuffing_ranks_ours_v2"]))
    # 持久化逐主题排名，供门控 bootstrap 分析
    json.dump(results, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "diagnostic_ranks.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
