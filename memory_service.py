"""
记忆库服务 (Memory Service)

作用：向量检索 + 经验存储
论文依据：余弦相似度检索 Top-k (k=3最佳)
"""

import json
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
import pickle


@dataclass
class ExperienceEntry:
    """经验条目"""
    scene: str  # 场景文本
    decision: Dict  # {"type": "ViewShift", "params": {...}}
    reasoning: List[str]  # 推理要点
    outcome: Dict  # {"success": bool, "quality": float, "time": float, "travel": float}
    tags: List[str]  # 标签：["高反光", "边界抓取"]
    timestamp: str = ""
    entry_id: str = ""


class SimpleEmbedder:
    """
    简单嵌入器（基于TF-IDF或词频）
    
    生产环境可替换为：
    - sentence-transformers
    - OpenAI embeddings
    - 其他预训练模型
    """
    
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.dim = 128
    
    def fit(self, texts: List[str]):
        """构建词表和IDF"""
        from collections import Counter
        
        # 构建词表
        all_words = []
        for text in texts:
            words = self._tokenize(text)
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        self.vocab = {word: idx for idx, word in enumerate(word_counts.keys())}
        
        # 计算IDF
        n_docs = len(texts)
        for word in self.vocab:
            doc_freq = sum(1 for text in texts if word in text)
            self.idf[word] = np.log((n_docs + 1) / (doc_freq + 1))
    
    def embed(self, text: str) -> np.ndarray:
        """文本 → 向量"""
        words = self._tokenize(text)
        vector = np.zeros(len(self.vocab))
        
        for word in words:
            if word in self.vocab:
                idx = self.vocab[word]
                vector[idx] += self.idf.get(word, 1.0)
        
        # L2归一化
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector
    
    def _tokenize(self, text: str) -> List[str]:
        """简单分词"""
        # 中文：字符级
        # 英文：空格分割
        import re
        # 提取中文字符和英文单词
        chinese = re.findall(r'[\u4e00-\u9fff]', text)
        english = re.findall(r'[a-zA-Z]+', text.lower())
        return chinese + english


class MemoryService:
    """
    记忆库服务
    
    功能：
    1. 向量检索（余弦相似度）
    2. 经验存储与加载
    3. Top-k检索（k=3推荐）
    """
    
    def __init__(self, db_path: str = "memory_db.json", use_embeddings: bool = True):
        self.db_path = Path(db_path)
        self.experiences: List[ExperienceEntry] = []
        self.embeddings: List[np.ndarray] = []
        self.embedder = SimpleEmbedder() if use_embeddings else None
        
        # 加载已有数据库
        if self.db_path.exists():
            self._load()
            print(f"✅ 加载记忆库: {len(self.experiences)}条记录")
        else:
            print(f"💡 创建新记忆库: {db_path}")
    
    def _load(self):
        """从文件加载"""
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 加载经验条目
            for exp_data in data.get('experiences', []):
                exp = ExperienceEntry(**exp_data)
                self.experiences.append(exp)
            
            # 重新生成嵌入
            if self.embedder and self.experiences:
                scenes = [exp.scene for exp in self.experiences]
                self.embedder.fit(scenes)
                self.embeddings = [self.embedder.embed(scene) for scene in scenes]
        
        except Exception as e:
            print(f"⚠️ 加载失败: {e}")
            self.experiences = []
            self.embeddings = []
    
    def _save(self):
        """保存到文件"""
        try:
            data = {
                'version': '1.0',
                'last_updated': datetime.now().isoformat(),
                'total_experiences': len(self.experiences),
                'experiences': [asdict(exp) for exp in self.experiences]
            }
            
            with open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        
        except Exception as e:
            print(f"⚠️ 保存失败: {e}")
    
    def embed(self, scene_text: str) -> np.ndarray:
        """场景文本 → 向量"""
        if self.embedder is None:
            return np.random.randn(128)  # fallback
        return self.embedder.embed(scene_text)
    
    def search(
        self,
        scene_text: str,
        k: int = 3,
        min_similarity: float = 0.1,
        tag_filter: Optional[List[str]] = None,
        strategy: str = 'similarity'  # 🔥 新增：检索策略
    ) -> List[Dict]:
        """
        多策略检索 Top-k
        
        策略选项:
            'similarity': 纯余弦相似度（默认）
            'quality': 优先高质量案例
            'hybrid': 混合（相似度 + 质量）
            'success_only': 只检索成功案例
            'recent': 优先最近案例
            'diverse': 多样性采样
        
        参数:
            scene_text: 当前场景描述
            k: 返回top-k条（推荐3-5）
            min_similarity: 最小相似度阈值
            tag_filter: 标签过滤
            strategy: 检索策略
        
        返回:
            [{"experience": ExperienceEntry, "similarity": float, "score": float}, ...]
        """
        if not self.experiences:
            return []
        
        # 获取查询向量
        query_vec = self.embed(scene_text)
        
        # 计算所有候选
        candidates = []
        for i, exp in enumerate(self.experiences):
            # 标签过滤
            if tag_filter and not any(tag in exp.tags for tag in tag_filter):
                continue
            
            if i < len(self.embeddings):
                exp_vec = self.embeddings[i]
                sim = self._cosine_similarity(query_vec, exp_vec)
            else:
                exp_vec = self.embed(exp.scene)
                sim = self._cosine_similarity(query_vec, exp_vec)
            
            if sim >= min_similarity:
                candidates.append({
                    'experience': exp,
                    'similarity': sim,
                    'index': i
                })
        
        # 根据策略排序
        if strategy == 'quality':
            return self._search_by_quality(candidates, k)
        elif strategy == 'hybrid':
            return self._search_hybrid(candidates, k)
        elif strategy == 'success_only':
            return self._search_success_only(candidates, k)
        elif strategy == 'recent':
            return self._search_recent(candidates, k)
        elif strategy == 'diverse':
            return self._search_diverse(candidates, k)
        else:  # 'similarity'
            candidates.sort(key=lambda x: x['similarity'], reverse=True)
            return candidates[:k]
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    # ========================================================================
    # 🔥 多种检索策略
    # ========================================================================
    
    def _search_by_quality(self, candidates: List[Dict], k: int) -> List[Dict]:
        """策略1：优先高质量案例"""
        for c in candidates:
            quality = c['experience'].outcome.get('quality', 0.0)
            # 综合分数 = 相似度 * 0.3 + 质量 * 0.7
            c['score'] = c['similarity'] * 0.3 + quality * 0.7
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]
    
    def _search_hybrid(self, candidates: List[Dict], k: int) -> List[Dict]:
        """策略2：混合（相似度 + 质量 + 效率）"""
        for c in candidates:
            exp = c['experience']
            quality = exp.outcome.get('quality', 0.0)
            rounds = exp.decision.get('rounds', 10)
            travel = exp.outcome.get('travel', 1.0)
            
            # 效率分数：轮数少、移动少
            efficiency = 1.0 / (rounds * 0.3 + travel * 0.7 + 0.1)
            
            # 综合分数 = 相似度40% + 质量40% + 效率20%
            c['score'] = (c['similarity'] * 0.4 + 
                         quality * 0.4 + 
                         efficiency * 0.2)
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]
    
    def _search_success_only(self, candidates: List[Dict], k: int) -> List[Dict]:
        """策略3：只检索成功案例"""
        success_candidates = [
            c for c in candidates 
            if c['experience'].outcome.get('success', False)
        ]
        
        if not success_candidates:
            # 如果没有成功案例，降级为普通检索
            success_candidates = candidates
        
        success_candidates.sort(key=lambda x: x['similarity'], reverse=True)
        return success_candidates[:k]
    
    def _search_recent(self, candidates: List[Dict], k: int) -> List[Dict]:
        """策略4：优先最近案例（时间衰减）"""
        from datetime import datetime
        
        for c in candidates:
            exp = c['experience']
            # 时间衰减
            try:
                timestamp = datetime.fromisoformat(exp.timestamp)
                age_hours = (datetime.now() - timestamp).total_seconds() / 3600
                time_weight = np.exp(-age_hours / 24)  # 24小时半衰期
            except:
                time_weight = 0.5  # fallback
            
            # 综合分数 = 相似度60% + 时间权重40%
            c['score'] = c['similarity'] * 0.6 + time_weight * 0.4
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]
    
    def _search_diverse(self, candidates: List[Dict], k: int) -> List[Dict]:
        """策略5：多样性采样（避免相似案例扎堆）"""
        if len(candidates) <= k:
            return candidates
        
        # 贪心多样性选择
        selected = []
        remaining = candidates.copy()
        
        # 先选最相似的
        remaining.sort(key=lambda x: x['similarity'], reverse=True)
        selected.append(remaining.pop(0))
        
        # 逐个选择与已选案例最不相似的
        while len(selected) < k and remaining:
            max_min_dist = -1
            best_idx = 0
            
            for i, cand in enumerate(remaining):
                # 计算与已选案例的最小距离
                min_dist = float('inf')
                for sel in selected:
                    # 场景文本差异
                    dist = 1 - self._scene_similarity(
                        cand['experience'].scene,
                        sel['experience'].scene
                    )
                    min_dist = min(min_dist, dist)
                
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = i
            
            selected.append(remaining.pop(best_idx))
        
        return selected
    
    def _scene_similarity(self, scene1: str, scene2: str) -> float:
        """简单场景相似度（用于多样性采样）"""
        # 基于共同词的比例
        words1 = set(self.embedder._tokenize(scene1) if self.embedder else scene1.split())
        words2 = set(self.embedder._tokenize(scene2) if self.embedder else scene2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0.0
    
    def add(
        self,
        scene: str,
        decision: Dict,
        reasoning: List[str],
        outcome: Dict,
        tags: List[str]
    ) -> str:
        """
        添加经验条目
        
        返回entry_id
        """
        entry_id = f"exp_{len(self.experiences)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        entry = ExperienceEntry(
            scene=scene,
            decision=decision,
            reasoning=reasoning,
            outcome=outcome,
            tags=tags,
            timestamp=datetime.now().isoformat(),
            entry_id=entry_id
        )
        
        self.experiences.append(entry)
        
        # 更新嵌入
        if self.embedder:
            # 如果是第一条，重新fit
            if len(self.experiences) == 1:
                self.embedder.fit([scene])
            # 否则直接计算新嵌入
            self.embeddings.append(self.embed(scene))
        
        self._save()
        
        print(f"✅ 新增经验: {entry_id}")
        return entry_id
    
    def prune(
        self,
        strategy: str = "keep_best",
        max_per_tag: int = 10
    ):
        """
        经验库修剪
        
        策略:
            - keep_best: 每个标签保留最佳N条
            - remove_duplicates: 移除相似度过高的条目
        """
        if strategy == "keep_best":
            # 按标签分组
            tag_groups = {}
            for exp in self.experiences:
                for tag in exp.tags:
                    if tag not in tag_groups:
                        tag_groups[tag] = []
                    tag_groups[tag].append(exp)
            
            # 每组保留最佳N条
            kept = set()
            for tag, exps in tag_groups.items():
                # 按outcome.quality排序
                exps.sort(key=lambda e: e.outcome.get('quality', 0), reverse=True)
                for exp in exps[:max_per_tag]:
                    kept.add(exp.entry_id)
            
            # 过滤
            self.experiences = [exp for exp in self.experiences if exp.entry_id in kept]
            
            # 重新计算嵌入
            if self.embedder:
                scenes = [exp.scene for exp in self.experiences]
                self.embedder.fit(scenes)
                self.embeddings = [self.embedder.embed(scene) for scene in scenes]
            
            self._save()
            print(f"✅ 修剪完成: 保留{len(self.experiences)}条")
    
    def get_statistics(self) -> Dict:
        """统计信息"""
        if not self.experiences:
            return {'total': 0}
        
        stats = {
            'total': len(self.experiences),
            'by_tag': {},
            'avg_quality': 0.0,
            'success_rate': 0.0
        }
        
        # 按标签统计
        for exp in self.experiences:
            for tag in exp.tags:
                if tag not in stats['by_tag']:
                    stats['by_tag'][tag] = 0
                stats['by_tag'][tag] += 1
        
        # 成功率
        success_count = sum(1 for exp in self.experiences if exp.outcome.get('success', False))
        stats['success_rate'] = success_count / len(self.experiences)
        
        # 平均质量
        qualities = [exp.outcome.get('quality', 0) for exp in self.experiences]
        stats['avg_quality'] = np.mean(qualities)
        
        return stats


def test_memory_service():
    """测试记忆服务"""
    print("="*70)
    print("🧪 测试记忆服务")
    print("="*70)
    
    # 创建记忆服务
    memory = MemoryService("test_memory_db.json")
    
    # 添加几条经验
    print("\n1. 添加经验...")
    
    memory.add(
        scene="桌面场景；不锈钢杯；遮挡60%，镜面反光强；距边界5cm；上次吸盘滑移；相机俯视35°；建议侧向平行夹爪；风险：边界。",
        decision={"type": "ViewShift", "params": {"dx": 0.15, "dy": -0.05, "dz": 0.10, "dyaw": 20}},
        reasoning=["遮挡大先换视角", "边界近右侧绕行"],
        outcome={"success": True, "quality": 0.84, "time": 13.2, "travel": 2.1},
        tags=["高反光", "边界抓取"]
    )
    
    memory.add(
        scene="桌面场景；banana；遮挡30%；相机俯视45°；建议俯视抓取。",
        decision={"type": "ApproachStep", "params": {"direction": "north", "step": 0.10}},
        reasoning=["遮挡不大直接靠近"],
        outcome={"success": True, "quality": 0.78, "time": 10.5, "travel": 1.5},
        tags=["常规抓取"]
    )
    
    memory.add(
        scene="箱体场景；apple；遮挡70%，镜面反光强；距边界3cm；风险：边界。",
        decision={"type": "ViewShift", "params": {"dx": 0.12, "dy": 0.08, "dz": 0.05}},
        reasoning=["遮挡严重需换视角", "边界风险高"],
        outcome={"success": True, "quality": 0.80, "time": 15.0, "travel": 2.5},
        tags=["高反光", "边界抓取", "高遮挡"]
    )
    
    # 测试检索
    print("\n2. 测试检索 (k=3)...")
    query_scene = "桌面场景；不锈钢杯；遮挡65%，镜面反光强；距边界4cm；风险：边界。"
    
    results = memory.search(query_scene, k=3)
    
    print(f"\n查询场景: {query_scene}")
    print(f"\nTop-3 相似经验:")
    for i, result in enumerate(results, 1):
        exp = result['experience']
        sim = result['similarity']
        print(f"\n  {i}. 相似度={sim:.3f}")
        print(f"     场景: {exp.scene[:50]}...")
        print(f"     决策: {exp.decision['type']}")
        print(f"     结果: 成功={exp.outcome['success']}, 质量={exp.outcome['quality']:.2f}")
    
    # 统计
    print("\n3. 统计信息...")
    stats = memory.get_statistics()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    
    print("\n✅ 测试完成")


if __name__ == "__main__":
    test_memory_service()
