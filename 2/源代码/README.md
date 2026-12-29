# 推理技术分组创新作业 —— 工业电机智能故障诊断

## 场景说明
以工业电机 M1 故障诊断为统一场景，贯穿：
- 确定性推理：一阶谓词逻辑 + 归结演绎（12 条子句的知识库）
- 不确定性推理：贝叶斯网络精确推理 + D-S 证据理论
- 创新融合：符号硬结论约束 + 概率/证据软置信度的混合推理框架

## 环境
```bash
pip install -r requirements.txt

运行
python main.py --task all       # 全部实验
python main.py --task basic     # 基础层：归结 + 贝叶斯 + D-S
python main.py --task optimize  # 进阶层：组合爆炸量化对比
python main.py --task hybrid    # 创新层：混合推理