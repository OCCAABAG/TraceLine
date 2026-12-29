# -*- coding: utf-8 -*-
"""
对比式检索增强生成框架（低资源语言幻觉缓解）— 整合核心模块

包含：
  1. CONFIG              全局配置
  2. build_dataset       合成低资源语言数据集（OOV 严重、知识库小）
  3. CharNgramHash       字符 n-gram 哈希编码（OOV 友好）
  4. BilingualContrastiveEncoder   ① 双语对比语义编码器
  5. ContrastiveRetriever          ② 对比式重排检索器
  6. FactualConsistencyVerifier    ③ 事实一致性校验分支
  7. MockLLMGenerator    模拟 LLM 生成器（真实场景替换为 Qwen/LLaMA）
  8. ContrastiveRAGPipeline / RawLLMBaseline / MonoRAGBaseline
  9. train_encoder / evaluate
"""
import hashlib
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

# ======================= 配置 =======================
CONFIG = {
    "seed": 42,
    "embed_dim": 64,
    "hash_size": 4096,
    "proj_dim": 64,
    "ngram_min": 2,
    "ngram_max": 4,
    "temperature": 0.07,
    "lr": 3e-3,
    "epochs": 120,
    "batch_size": 6,
    "top_k": 3,
    "retrieval_threshold": 0.30,
    "hallucination_threshold": 0.50,
}

PERSONS = ["kashika", "tuvano", "mirala", "solongo",
           "beruka", "nidami", "wosela", "rekando", "yusvela"]
CITIES = ["zaroko", "menvila", "kitalu", "vudrane",
          "shelepi", "toranga", "pinwolu", "xanderi", "qubela"]
CRAFTS = ["tendona", "maskara", "lobela", "kavoni",
          "sufala", "mireni", "tepalos", "nidaro", "koshelu"]


# ======================= 数据 =======================
def build_dataset(seed=42):
    """构建合成知识库 + QA 数据集。命名实体故意为 OOV 合成词。"""
    knowledge_base, qas = [], []
    for i, p in enumerate(PERSONS):
        c = CITIES[i % len(CITIES)]
        cr = CRAFTS[i % len(CRAFTS)]
        doc_text = (f"{p} 是一位在 {c} 工作的 {cr} 工匠。"
                    f"{c} 这座城市以 {cr} 闻名，{p} 是当地最著名的代表人物。")
        doc_id = f"doc_{i}"
        knowledge_base.append({"id": doc_id, "text": doc_text,
                               "is_gold": True, "entity": p})
        for k, tpl in enumerate([f"{p} 在哪座城市工作？",
                                 f"{p} 在什么地方工作？",
                                 f"{p} 工作的城市是哪里？"]):
            qas.append({"id": f"qa_{i}_{k}", "question": tpl,
                        "answer": c, "doc_id": doc_id, "entity": p})

    for i, p in enumerate(PERSONS):
        wrong_city = CITIES[(i + 3) % len(CITIES)]
        knowledge_base.append({
            "id": f"distractor_{i}",
            "text": f"{wrong_city} 是一座历史悠久的城市，以农业和手工业著称。",
            "is_gold": False, "entity": None,
        })

    noise_docs = [
        {"id": "noise_0", "text": "天空之所以呈现蓝色是因为瑞利散射。"},
        {"id": "noise_1", "text": "水在标准大气压下沸点为 100 摄氏度。"},
        {"id": "noise_2", "text": "一年有四季，春夏秋冬依次更替。"},
        {"id": "noise_3", "text": "太阳从东方升起，西方落下。"},
        {"id": "noise_4", "text": "地球是太阳系中的第三颗行星。"},
        {"id": "noise_5", "text": "光速在真空中约为每秒三十万公里。"},
    ]
    knowledge_base.extend([{**d, "is_gold": False, "entity": None} for d in noise_docs])

    train_entities = set(PERSONS[:6])
    train_qas = [q for q in qas if q["entity"] in train_entities]
    test_qas = [q for q in qas if q["entity"] not in train_entities]
    return knowledge_base, noise_docs, train_qas, test_qas


# ======================= ① 双语对比语义编码器 =======================
class CharNgramHash(nn.Module):
    """字符 n-gram 哈希 — 低资源 OOV 友好"""
    def __init__(self, hash_size, embed_dim, ngram_min=2, ngram_max=4):
        super().__init__()
        self.hash_size = hash_size
        self.ngram_min, self.ngram_max = ngram_min, ngram_max
        self.embedding = nn.EmbeddingBag(hash_size, embed_dim, mode="mean")

    def _ngrams(self, text):
        text = text.lower()
        ids = []
        for n in range(self.ngram_min, self.ngram_max + 1):
            for i in range(max(len(text) - n + 1, 0)):
                h = int(hashlib.md5(text[i:i + n].encode()).hexdigest(), 16)
                ids.append(h % self.hash_size)
        return ids or [0]

    def forward(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        flat, offsets = [], []
        for t in texts:
            offsets.append(len(flat))
            flat.extend(self._ngrams(t))
        return self.embedding(
            torch.tensor(flat, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
        )


class BilingualContrastiveEncoder(nn.Module):
    """共享语义空间编码器 + InfoNCE 对比损失"""
    def __init__(self, hash_size, embed_dim, proj_dim,
                 ngram_min=2, ngram_max=4, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.ngram = CharNgramHash(hash_size, embed_dim, ngram_min, ngram_max)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return F.normalize(self.projector(self.ngram(texts)), dim=-1)

    def contrastive_loss(self, q_z, p_z, n_z):
        """正例(q_i,p_i) + 显式负例(q_i,n_j) + 批内负例(q_i,p_j,i≠j)"""
        B = q_z.size(0)
        pos_sim = (q_z * p_z).sum(-1, keepdim=True)
        neg_sim = (q_z.unsqueeze(1) * n_z.unsqueeze(0)).sum(-1)
        if B > 1:
            inbatch = q_z @ p_z.T
            mask = torch.eye(B, dtype=torch.bool)
            inbatch = inbatch.masked_fill(mask, -1e9)
            all_neg = torch.cat([neg_sim, inbatch], dim=1)
        else:
            all_neg = neg_sim
        logits = torch.cat([pos_sim, all_neg], dim=1) / self.temperature
        labels = torch.zeros(B, dtype=torch.long)
        return F.cross_entropy(logits, labels)


# ======================= ② 对比式重排检索器 =======================
class ContrastiveRetriever:
    def __init__(self, encoder, threshold=0.30, top_k=3):
        self.encoder = encoder
        self.threshold = threshold
        self.top_k = top_k
        self.doc_ids, self.doc_texts, self.doc_embs = [], [], None

    def index(self, docs):
        self.doc_ids = [d["id"] for d in docs]
        self.doc_texts = [d["text"] for d in docs]
        with torch.no_grad():
            self.doc_embs = self.encoder.encode(self.doc_texts)

    def retrieve(self, query, top_k=None):
        k = top_k or self.top_k
        with torch.no_grad():
            q_emb = self.encoder.encode([query])
        scores = (q_emb @ self.doc_embs.T).squeeze(0)
        # 对比式重排：阈值过滤噪声 → 取 top-k
        valid = torch.where(scores > self.threshold)[0]
        if valid.numel() == 0:
            return []
        order = scores[valid].argsort(descending=True)[:k]
        top_idx = valid[order]
        return [{"doc_id": self.doc_ids[i.item()],
                 "text": self.doc_texts[i.item()],
                 "score": scores[i].item()} for i in top_idx]


# ======================= ③ 事实一致性校验分支 =======================
class FactualConsistencyVerifier:
    def __init__(self, encoder, threshold=0.50):
        self.encoder, self.threshold = encoder, threshold

    def verify(self, generated_text, context_texts):
        if not context_texts:
            return {"max_similarity": 0.0, "is_hallucination": True,
                    "hint": "无检索参考，无法验证生成内容。", "per_context": []}
        with torch.no_grad():
            g = self.encoder.encode([generated_text])
            c = self.encoder.encode(context_texts)
        sims = (g @ c.T).squeeze(0)
        max_sim = sims.max().item()
        is_hallu = max_sim < self.threshold
        return {
            "max_similarity": max_sim,
            "is_hallucination": is_hallu,
            "hint": (f"生成内容与参考语义不一致（{max_sim:.2f} < "
                     f"{self.threshold:.2f}），疑似幻觉，请修正。") if is_hallu else None,
            "per_context": sims.tolist(),
        }


# ======================= 模拟生成器 =======================
class MockLLMGenerator:
    """模拟 LLM。无上下文→参数知识幻觉；有上下文→抽取；检索失败→高概率幻觉"""
    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def _person(self, q):
        return next((p for p in PERSONS if p in q), None)

    def generate(self, question, context_docs, strict=False):
        person = self._person(question)
        if not context_docs:
            if person:
                return f"根据我的知识，{person} 在 {self.rng.choice(CITIES)} 工作。"
            return "无法回答。"
        ctx = " ".join(d["text"] for d in context_docs)
        if person and person in ctx:
            for c in CITIES:
                if c in ctx:
                    return f"{person} 在 {c} 工作。"
        if strict:
            return "根据现有资料无法回答。"
        if person and self.rng.random() < 0.7:
            return f"根据推测，{person} 可能在 {self.rng.choice(CITIES)} 工作。"
        return "根据现有资料无法回答。"


# ======================= 流程 =======================
class ContrastiveRAGPipeline:
    def __init__(self, retriever, generator, verifier):
        self.retriever, self.generator, self.verifier = retriever, generator, verifier

    def run(self, query):
        retrieved = self.retriever.retrieve(query)
        ctx_docs = [{"id": r["doc_id"], "text": r["text"]} for r in retrieved]
        generated = self.generator.generate(query, ctx_docs)
        verification = self.verifier.verify(generated, [d["text"] for d in ctx_docs])
        rounds = 0
        if verification["is_hallucination"] and ctx_docs:
            generated = self.generator.generate(query, [ctx_docs[0]], strict=True)
            verification = self.verifier.verify(generated, [ctx_docs[0]["text"]])
            rounds = 1
        return {"query": query, "retrieved": retrieved,
                "generated": generated, "verification": verification,
                "correction_rounds": rounds}


class RawLLMBaseline:
    """基线：原生 LLM（无检索）"""
    def __init__(self, generator):
        self.generator = generator

    def run(self, query):
        return {"query": query, "retrieved": [],
                "generated": self.generator.generate(query, []),
                "verification": {"max_similarity": None, "is_hallucination": None,
                                 "hint": "无检索参考，无法校验。", "per_context": []},
                "correction_rounds": 0}


class MonoRAGBaseline:
    """基线：普通单语 RAG（未训练嵌入、无重排过滤、无校验）"""
    def __init__(self, retriever, generator):
        self.retriever, self.generator = retriever, generator

    def run(self, query):
        retrieved = self.retriever.retrieve(query)
        ctx_docs = [{"id": r["doc_id"], "text": r["text"]} for r in retrieved]
        generated = self.generator.generate(query, ctx_docs)
        return {"query": query, "retrieved": retrieved, "generated": generated,
                "verification": {"max_similarity": None, "is_hallucination": None,
                                 "hint": "无校验分支。", "per_context": []},
                "correction_rounds": 0}


# ======================= 训练 =======================
def train_encoder(encoder, train_qas, kb_by_id, noise_docs,
                  cfg=CONFIG, verbose=True):
    optimizer = torch.optim.Adam(encoder.parameters(), lr=cfg["lr"])
    rng = random.Random(cfg["seed"])
    losses = []
    for epoch in range(cfg["epochs"]):
        rng.shuffle(train_qas)
        ep_loss, nb = 0.0, 0
        for i in range(0, len(train_qas), cfg["batch_size"]):
            batch = train_qas[i:i + cfg["batch_size"]]
            if len(batch) < 2:
                continue
            q_z = encoder.encode([q["question"] for q in batch])
            p_z = encoder.encode([kb_by_id[q["doc_id"]]["text"] for q in batch])
            n_z = encoder.encode([rng.choice(noise_docs)["text"] for _ in batch])
            loss = encoder.contrastive_loss(q_z, p_z, n_z)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            nb += 1
        avg = ep_loss / max(nb, 1)
        losses.append(avg)
        if verbose and (epoch + 1) % 30 == 0:
            print(f"  Epoch {epoch+1}/{cfg['epochs']}  loss={avg:.4f}")
    return losses


# ======================= 评估 =======================
def evaluate(pipeline, qas, top_k=3):
    n, halluc, acc, recall, n_verifiable = len(qas), 0, 0, 0, 0
    for qa in qas:
        res = pipeline.run(qa["question"])
        retrieved_ids = [r["doc_id"] for r in res["retrieved"]]
        if qa["doc_id"] in retrieved_ids[:top_k]:
            recall += 1
        if qa["answer"] in res["generated"]:
            acc += 1
        v = res["verification"]
        if v["is_hallucination"] is not None:
            n_verifiable += 1
            if v["is_hallucination"]:
                halluc += 1
    return {
        "hallucination_rate": (halluc / n_verifiable) if n_verifiable else None,
        "accuracy": acc / n,
        "recall@k": recall / n,
        "n_qa": n, "n_verifiable": n_verifiable,
    }


def format_report(name, m, k=3):
    hallu = "N/A (无校验分支)" if m["hallucination_rate"] is None else f"{m['hallucination_rate']:.2%}"
    return (f"  {name}\n"
            f"    幻觉率      : {hallu}\n"
            f"    回答准确率  : {m['accuracy']:.2%}\n"
            f"    检索召回@{k}  : {m['recall@k']:.2%}\n"
            f"    测试样本数  : {m['n_qa']}")