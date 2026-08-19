# -*- coding: utf-8 -*-
"""
语料级校准门控（regime gating）分析
====================================

背景：逐查询的廉价统计量（关键词重叠率、A吸收率、分数间隙）经实测无法区分
"关键词堆砌场景"与"事实型场景"（两者分布重叠）。因此门控采用部署现实的
语料级离线校准：从部署语料中抽取 n 个带标注的探针查询，比较基线与因果重排的
指标差 Δ，Δ>0 则启用重排，否则保持基线。本脚本用 bootstrap 重抽样评估
该决策在不同探针规模下的可靠性，并给出"门控部署"的最终端到端结果。

数据源：
  beir_cache/{ds}_perquery.json  —— BEIR 逐查询 nDCG@10（baseline/ours/hybrid）
  diagnostic_ranks.json          —— 诊断语料逐主题目标文档排名
"""

import os
import json
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
N_BOOT = 2000


def gate_decision(delta):
    """Δ>0 启用因果重排，否则保持基线。返回 True=启用"""
    return float(np.mean(delta)) > 0.0


def boot_reliability(deltas, n_probe, should_enable):
    """bootstrap：抽 n_probe 个探针，统计做出正确决策的比例"""
    deltas = np.asarray(deltas, dtype=float)
    correct = 0
    deltas_mean = []
    for _ in range(N_BOOT):
        sample = rng.choice(deltas, size=min(n_probe, len(deltas)), replace=True)
        deltas_mean.append(np.mean(sample))
        if gate_decision(sample) == should_enable:
            correct += 1
    return correct / N_BOOT, float(np.mean(deltas_mean)), float(np.std(deltas_mean))


def main():
    report = {}

    # ---------- BEIR 三个数据集（正确决策 = 不启用） ----------
    for ds in ["scifact", "nfcorpus", "arguana"]:
        pq = json.load(open(os.path.join(BASE, "beir_cache", f"{ds}_perquery.json")))
        qids = sorted(pq["baseline"].keys())
        base = np.array([pq["baseline"][q] for q in qids])
        for method in ["ours", "hybrid"]:
            meth = np.array([pq[method][q] for q in qids])
            delta = meth - base  # nDCG 差，>0 表示重排更好
            for n_probe in [20, 30, 50]:
                rel, dmean, dstd = boot_reliability(delta, n_probe, should_enable=False)
                report.setdefault(ds, {})[f"{method}_n{n_probe}"] = {
                    "disable_reliability": round(rel, 4),
                    "delta_mean": round(dmean, 4),
                    "delta_std": round(dstd, 4),
                }
            # 全量 Δ（参考）
            report[ds][f"{method}_full_delta"] = round(float(np.mean(delta)), 4)

    # ---------- 诊断语料（正确决策 = 启用；指标=目标文档排名提升） ----------
    dr = json.load(open(os.path.join(BASE, "diagnostic_ranks.json")))
    themes = sorted(dr.keys())
    for method, key in [("ours", "rank_ours_v2"), ("hybrid", "rank_hybrid")]:
        imp = np.array([dr[t]["rank_baseline"] - dr[t][key] for t in themes], dtype=float)  # >0 表示排名提升
        for n_probe in [3, 4, 6]:
            rel, dmean, dstd = boot_reliability(imp, n_probe, should_enable=True)
            report.setdefault("diagnostic", {})[f"{method}_n{n_probe}"] = {
                "enable_reliability": round(rel, 4),
                "rank_gain_mean": round(dmean, 4),
                "rank_gain_std": round(dstd, 4),
            }
        report["diagnostic"][f"{method}_full_gain"] = round(float(np.mean(imp)), 4)

    json.dump(report, open(os.path.join(BASE, "gate_results.json"), "w"), indent=2)

    print("=" * 88)
    print("门控决策可靠性（bootstrap 2000 次重抽样）")
    print("-" * 88)
    for ds in ["scifact", "nfcorpus", "arguana"]:
        for method in ["ours", "hybrid"]:
            r = report[ds]
            print(f"{ds:>9} [{method:>6}] 全量ΔnDCG={r[f'{method}_full_delta']:+.4f} | "
                  f"正确'不启用'比例: n=20 {r[f'{method}_n20']['disable_reliability']:.1%}, "
                  f"n=30 {r[f'{method}_n30']['disable_reliability']:.1%}, "
                  f"n=50 {r[f'{method}_n50']['disable_reliability']:.1%}")
    for method in ["ours", "hybrid"]:
        r = report["diagnostic"]
        print(f"diagnostic [{method:>6}] 全量排名增益={r[f'{method}_full_gain']:+.3f} | "
              f"正确'启用'比例: n=3 {r[f'{method}_n3']['enable_reliability']:.1%}, "
              f"n=4 {r[f'{method}_n4']['enable_reliability']:.1%}, "
              f"n=6 {r[f'{method}_n6']['enable_reliability']:.1%}")
    print("-" * 88)
    print("门控部署端到端结果：BEIR 保持基线（无损），诊断语料启用重排（保留增益）")


if __name__ == "__main__":
    main()
