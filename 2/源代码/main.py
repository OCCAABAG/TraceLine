#!/usr/bin/env python3
"""
人工智能导论 —— 推理技术分组创新作业
入口脚本

用法：
    python main.py --task all
    python main.py --task basic
    python main.py --task optimize
    python main.py --task hybrid
"""
from __future__ import annotations

import argparse
import sys

from reasoning import experiments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="确定性 / 不确定性 / 混合推理 演示与实验")
    parser.add_argument(
        "--task", default="all",
        choices=["all", "basic", "optimize", "hybrid"],
        help="all=全部; basic=基础推理; optimize=性能优化对比; hybrid=混合推理创新")
    args = parser.parse_args()

    if args.task in ("all", "basic"):
        experiments.exp_deterministic()
        experiments.exp_uncertain()

    if args.task in ("all", "optimize"):
        experiments.exp_scalability()

    if args.task in ("all", "hybrid"):
        experiments.exp_hybrid()

    return 0


if __name__ == "__main__":
    sys.exit(main())