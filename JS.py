import numpy as np
from collections import Counter
import math

def read_file(filename):
    """读取文件，返回{概念: 出现次数}字典"""
    counts = {}
    with open(filename, 'r') as f:
        for line in f:
            concept, count = line.strip().split()
            counts[concept] = int(count)
    return counts

def normalize(dist):
    """归一化概率分布（总和=1）"""
    total = sum(dist.values())
    return {k: v / total for k, v in dist.items()}

def kl_divergence(p, q):
    """计算KL散度 KL(p || q)"""
    kl = 0.0
    for key in p:
        if p[key] > 0 and q[key] > 0:
            kl += p[key] * math.log(p[key] / q[key])
    return kl

def js_divergence(p, q):
    """计算JS散度"""
    # 计算混合分布 M = (P + Q)/2
    m = {key: (p.get(key, 0) + q.get(key, 0)) / 2 for key in set(p) | set(q)}
    # 计算 KL(P||M) 和 KL(Q||M)
    kl_pm = kl_divergence(p, m)
    kl_qm = kl_divergence(q, m)
    return (kl_pm + kl_qm) / 2

# ===== 主流程 =====
# 1. 处理文件3构建分布3
counts3 = read_file('file3.txt')
total3 = sum(counts3.values())
freq3 = {concept: count / total3 for concept, count in counts3.items()}
top27_concepts = dict(sorted(freq3.items(), key=lambda x: x[1], reverse=True)[:27])
dist3 = normalize(top27_concepts)  # 归一化得到概率分布

# 2. 处理文件1构建分布1
counts1 = read_file('file1.txt')
total1 = sum(counts1.values())
freq1 = {concept: counts1.get(concept, 0) / total1 for concept in dist3}
dist1 = normalize(freq1)  # 归一化到27个概念

# 3. 处理文件2构建分布2
counts2 = read_file('file2.txt')
total2 = sum(counts2.values())
freq2 = {concept: counts2.get(concept, 0) / total2 for concept in dist3}
dist2 = normalize(freq2)  # 归一化到27个概念

# 4. 计算JS散度
JS_13 = js_divergence(dist1, dist3)
JS_23 = js_divergence(dist2, dist3)

print(f"JS(Distribution1 || Distribution3) = {JS_13:.6f}")
print(f"JS(Distribution2 || Distribution3) = {JS_23:.6f}")