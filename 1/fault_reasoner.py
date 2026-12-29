"""面向输送线的规则与知识图谱混合故障诊断 Demo。

运行：
    python fault_reasoner.py --demo
    python fault_reasoner.py --evaluate
    python fault_reasoner.py --interactive
"""

from __future__ import annotations

import argparse
import html
import statistics
import textwrap
import time
import webbrowser
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Rule:
    rule_id: str
    conditions: frozenset[str]
    conclusion: str
    priority: int
    explanation: str


@dataclass(frozen=True)
class RuleMatch:
    rule: Rule
    matched_facts: tuple[str, ...]


class RuleEngine:
    """用集合包含关系实现确定性的产生式规则正向推理。"""

    def __init__(self, rules: Iterable[Rule]) -> None:
        self.rules = list(rules)

    def infer(self, facts: Iterable[str]) -> list[RuleMatch]:
        fact_set = frozenset(facts)
        matches = [
            RuleMatch(rule, tuple(sorted(rule.conditions)))
            for rule in self.rules
            if rule.conditions <= fact_set
        ]
        return sorted(
            matches,
            key=lambda item: (
                item.rule.priority,
                len(item.rule.conditions),
                item.rule.rule_id,
            ),
            reverse=True,
        )


class KnowledgeGraph:
    """以 (头实体, 关系, 尾实体) 三元组保存小型知识图谱。"""

    def __init__(self, triples: Iterable[tuple[str, str, str]]) -> None:
        self.triples = list(triples)
        self.adjacency: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for head, relation, tail in self.triples:
            self.adjacency[head].append((relation, tail))

    def objects(self, subject: str, relation: str) -> list[str]:
        return [tail for rel, tail in self.adjacency.get(subject, []) if rel == relation]

    def shortest_path(
        self,
        start: str,
        target: str,
        allowed_relations: set[str] | None = None,
        max_depth: int = 8,
    ) -> list[tuple[str, str, str]]:
        """BFS 查找从 start 到 target 的最短关系路径。"""
        queue = deque([(start, [])])
        visited = {start}
        while queue:
            node, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            for relation, tail in self.adjacency.get(node, []):
                if allowed_relations and relation not in allowed_relations:
                    continue
                next_path = path + [(node, relation, tail)]
                if tail == target:
                    return next_path
                if tail not in visited:
                    visited.add(tail)
                    queue.append((tail, next_path))
        return []


@dataclass(frozen=True)
class Diagnosis:
    fault_id: str
    fault_name: str
    rule_id: str
    explanation: str
    action: str
    matched_facts: tuple[str, ...]
    impact_path: tuple[tuple[str, str, str], ...]


LABELS = {
    "bearing_wear": "轴承磨损",
    "motor_overload": "电机过载",
    "belt_tension_insufficient": "皮带张力不足",
    "temp_sensor_fault": "温度传感器故障",
    "safety_interlock_triggered": "安全联锁触发",
    "coupling_misalignment": "联轴器不对中",
    "bearing": "轴承",
    "motor": "驱动电机",
    "coupling": "联轴器",
    "drive_roller": "驱动滚筒",
    "conveyor_belt": "输送皮带",
    "temperature_sensor": "温度传感器",
    "safety_door": "安全门",
    "control_cabinet": "控制柜",
    "inverter": "变频器",
    "production_line": "生产线",
    "inspect_and_lubricate_bearing": "停机检查轴承游隙与润滑状态，必要时更换轴承",
    "reduce_load_and_check_motor": "降低负载并检查电机散热、电流及堵转情况",
    "adjust_belt_tension": "停机后校正皮带张力与滚筒对中",
    "repair_temperature_sensor": "检查传感器供电与接线，校准或更换传感器",
    "close_door_and_reset": "确认人员安全，关闭安全门并按规程复位",
    "align_coupling": "检查底座与联轴器同轴度，完成找正后复测振动",
}


RELATION_LABELS = {
    "occurs_in": "发生于",
    "part_of": "属于",
    "connects": "连接",
    "drives": "驱动",
    "affects": "影响",
    "monitors": "监测",
    "connected_to": "连接到",
    "controls": "控制",
    "powers": "供电给",
}


FACT_LABELS = {
    "abnormal_vibration": "振动异常",
    "bearing_temperature_high": "轴承温度升高",
    "current_overload": "电流过载",
    "motor_temperature_high": "电机温度升高",
    "speed_drop": "带速下降",
    "belt_slip_signal": "皮带打滑信号",
    "temperature_signal_missing": "温度信号缺失",
    "temperature_sensor_offline": "温度传感器离线",
    "emergency_stop": "急停信号",
    "safety_door_open": "安全门打开",
    "oil_color_dark": "润滑油颜色变深",
    "noise_unknown": "未知噪声",
    "humidity_high": "环境湿度偏高",
    "display_flicker": "显示屏闪烁",
}


def build_system() -> tuple[RuleEngine, KnowledgeGraph]:
    rules = [
        Rule(
            "R1",
            frozenset({"abnormal_vibration", "bearing_temperature_high"}),
            "bearing_wear",
            90,
            "轴承振动异常且轴承温度升高，满足轴承磨损规则。",
        ),
        Rule(
            "R2",
            frozenset({"current_overload", "motor_temperature_high"}),
            "motor_overload",
            85,
            "电流过载且电机温度升高，满足电机过载规则。",
        ),
        Rule(
            "R3",
            frozenset({"speed_drop", "belt_slip_signal"}),
            "belt_tension_insufficient",
            80,
            "带速下降且出现打滑信号，满足皮带张力不足规则。",
        ),
        Rule(
            "R4",
            frozenset({"temperature_signal_missing", "temperature_sensor_offline"}),
            "temp_sensor_fault",
            75,
            "温度信号缺失且传感器离线，满足温度传感器故障规则。",
        ),
        Rule(
            "R5",
            frozenset({"emergency_stop", "safety_door_open"}),
            "safety_interlock_triggered",
            100,
            "急停信号与安全门打开同时出现，满足安全联锁规则。",
        ),
        Rule(
            "R6",
            frozenset({"abnormal_vibration", "current_overload"}),
            "coupling_misalignment",
            88,
            "振动异常与电流过载同时出现，满足联轴器不对中规则。",
        ),
    ]

    triples = [
        ("bearing_wear", "occurs_in", "bearing"),
        ("bearing", "part_of", "motor"),
        ("motor_overload", "occurs_in", "motor"),
        ("coupling_misalignment", "occurs_in", "coupling"),
        ("coupling", "connects", "drive_roller"),
        ("belt_tension_insufficient", "occurs_in", "conveyor_belt"),
        ("temp_sensor_fault", "occurs_in", "temperature_sensor"),
        ("temperature_sensor", "monitors", "motor"),
        ("safety_interlock_triggered", "occurs_in", "safety_door"),
        ("safety_door", "connected_to", "control_cabinet"),
        ("control_cabinet", "controls", "inverter"),
        ("inverter", "powers", "motor"),
        ("motor", "drives", "drive_roller"),
        ("drive_roller", "drives", "conveyor_belt"),
        ("conveyor_belt", "affects", "production_line"),
        ("bearing_wear", "handled_by", "inspect_and_lubricate_bearing"),
        ("motor_overload", "handled_by", "reduce_load_and_check_motor"),
        ("belt_tension_insufficient", "handled_by", "adjust_belt_tension"),
        ("temp_sensor_fault", "handled_by", "repair_temperature_sensor"),
        ("safety_interlock_triggered", "handled_by", "close_door_and_reset"),
        ("coupling_misalignment", "handled_by", "align_coupling"),
    ]
    return RuleEngine(rules), KnowledgeGraph(triples)


def diagnose(facts: Iterable[str]) -> list[Diagnosis]:
    engine, graph = build_system()
    matches = engine.infer(facts)
    operational_relations = {
        "occurs_in",
        "part_of",
        "connects",
        "drives",
        "affects",
        "monitors",
        "connected_to",
        "controls",
        "powers",
    }
    diagnoses: list[Diagnosis] = []
    for match in matches:
        fault_id = match.rule.conclusion
        actions = graph.objects(fault_id, "handled_by")
        path = graph.shortest_path(
            fault_id,
            "production_line",
            allowed_relations=operational_relations,
        )
        diagnoses.append(
            Diagnosis(
                fault_id=fault_id,
                fault_name=LABELS[fault_id],
                rule_id=match.rule.rule_id,
                explanation=match.rule.explanation,
                action=LABELS[actions[0]] if actions else "请人工复核",
                matched_facts=match.matched_facts,
                impact_path=tuple(path),
            )
        )
    return diagnoses


def format_path(path: Sequence[tuple[str, str, str]]) -> str:
    if not path:
        return "知识图谱中暂未找到到生产线的影响路径"
    pieces = [LABELS.get(path[0][0], path[0][0])]
    for _, relation, tail in path:
        pieces.append(f"--{RELATION_LABELS.get(relation, relation)}--> {LABELS.get(tail, tail)}")
    return " ".join(pieces)


def _svg_text(value: str) -> str:
    return html.escape(value, quote=True)


def _node(x: int, y: int, width: int, height: int, text: str, color: str) -> str:
    max_chars = max(6, int(width / 18) - 1)
    lines = [
        wrapped
        for source_line in text.split("\n")
        for wrapped in (textwrap.wrap(source_line, width=max_chars) or [""])
    ]
    text_y = y + height / 2 - (len(lines) - 1) * 12
    tspans = "".join(
        f'<tspan x="{x + width / 2}" y="{text_y + index * 24}">{_svg_text(line)}</tspan>'
        for index, line in enumerate(lines)
    )
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="16" '
        f'fill="{color}" stroke="#29445f" stroke-width="2"/>'
        f'<text text-anchor="middle" font-size="18" font-weight="600" fill="#172b3a">{tspans}</text>'
    )


def _arrow(x1: int, y1: int, x2: int, y2: int, label: str = "") -> str:
    label_svg = ""
    if label:
        label_svg = (
            f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 8}" '
            f'text-anchor="middle" font-size="14" fill="#49657a">{_svg_text(label)}</text>'
        )
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        'stroke="#49657a" stroke-width="3" marker-end="url(#arrow)"/>'
        + label_svg
    )


def render_reasoning_svg(
    facts: Iterable[str],
    diagnosis: Diagnosis | None,
    title: str = "设备故障推理关系图",
) -> str:
    """将一次推理过程绘制为可缩放的 SVG 图片。"""
    fact_list = sorted(facts)
    fact_text = "\n".join(FACT_LABELS.get(item, item) for item in fact_list) or "无输入事实"

    svg: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#49657a"/></marker></defs>',
        '<rect width="1600" height="900" fill="#f5f8fb"/>',
        f'<text x="800" y="58" text-anchor="middle" font-size="34" font-weight="700" fill="#12324a">{_svg_text(title)}</text>',
        '<text x="70" y="112" font-size="20" font-weight="700" fill="#24658f">① 产生式规则推理</text>',
        _node(70, 170, 260, 150, "输入事实\n" + fact_text, "#dff2ff"),
    ]

    if diagnosis is None:
        svg.extend(
            [
                _arrow(330, 245, 520, 245, "规则匹配"),
                _node(520, 190, 300, 110, "未命中任何规则", "#ffe8b8"),
                _arrow(820, 245, 1010, 245, "保持谨慎"),
                _node(1010, 190, 330, 110, "知识不足\n转交人工复核", "#ffd9d9"),
                '<text x="70" y="430" font-size="20" font-weight="700" fill="#24658f">② 推理说明</text>',
                _node(70, 470, 1270, 130, "系统没有为了给出答案而猜测故障。\n只有事实满足完整规则条件时才输出确定诊断。", "#ffffff"),
            ]
        )
    else:
        matched = " + ".join(FACT_LABELS.get(item, item) for item in diagnosis.matched_facts)
        svg.extend(
            [
                _arrow(330, 245, 470, 245, "条件满足"),
                _node(470, 185, 270, 120, f"规则 {diagnosis.rule_id}\n{matched}", "#e7ddff"),
                _arrow(740, 245, 880, 245, "推出"),
                _node(880, 190, 280, 110, "故障结论\n" + diagnosis.fault_name, "#ffd9df"),
                _arrow(1160, 245, 1300, 245, "给出处置"),
                _node(1300, 175, 250, 140, "维修建议\n" + diagnosis.action, "#dff5df"),
                '<text x="70" y="405" font-size="20" font-weight="700" fill="#24658f">② 知识图谱影响路径</text>',
            ]
        )

        if diagnosis.impact_path:
            nodes = [diagnosis.impact_path[0][0]] + [tail for _, _, tail in diagnosis.impact_path]
            relations = [relation for _, relation, _ in diagnosis.impact_path]
            count = len(nodes)
            available = 1450
            node_width = min(210, max(145, int((available - (count - 1) * 70) / count)))
            gap = (available - count * node_width) / max(1, count - 1)
            x_positions = [70 + index * (node_width + gap) for index in range(count)]
            for index, node_id in enumerate(nodes):
                color = "#ffd9df" if index == 0 else ("#dff5df" if index == count - 1 else "#fff0c9")
                svg.append(_node(int(x_positions[index]), 470, node_width, 90, LABELS.get(node_id, node_id), color))
                if index < len(relations):
                    svg.append(
                        _arrow(
                            int(x_positions[index] + node_width),
                            515,
                            int(x_positions[index + 1]),
                            515,
                            RELATION_LABELS.get(relations[index], relations[index]),
                        )
                    )
        else:
            svg.append(_node(70, 470, 600, 90, "知识图谱中暂无完整影响路径", "#ffe8b8"))

        svg.extend(
            [
                '<text x="70" y="660" font-size="20" font-weight="700" fill="#24658f">③ 可解释结论</text>',
                _node(70, 700, 1480, 120, diagnosis.explanation + "\n影响路径：" + format_path(diagnosis.impact_path), "#ffffff"),
            ]
        )

    svg.append('<text x="800" y="870" text-anchor="middle" font-size="15" fill="#6d7f8c">产生式规则负责得出故障结论，知识图谱负责解释设备影响链。</text>')
    svg.append("</svg>")
    return "".join(svg)


def save_reasoning_visual(
    facts: Iterable[str],
    diagnosis: Diagnosis | None,
    output_path: Path,
    title: str = "设备故障推理关系图",
    open_after: bool = True,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_reasoning_svg(facts, diagnosis, title), encoding="utf-8")
    if open_after:
        webbrowser.open(output_path.resolve().as_uri())
    return output_path.resolve()


def save_visual_gallery(images: Sequence[Path], output_path: Path, open_after: bool = True) -> Path:
    """生成一个浏览器汇总页，让预设案例的推理图片一次性展示。"""
    cards = "".join(
        f'<section><h2>{_svg_text(image.stem)}</h2><img src="{_svg_text(image.name)}" alt="{_svg_text(image.stem)}推理关系图"></section>'
        for image in images
    )
    content = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>设备故障推理关系图</title>
<style>
body{{margin:0;padding:32px;background:#eef3f7;color:#12324a;font-family:'Microsoft YaHei',sans-serif}}
h1{{text-align:center}}section{{max-width:1500px;margin:28px auto;padding:20px;background:white;border-radius:18px;box-shadow:0 8px 24px #2345}}
h2{{margin:0 0 12px;font-size:22px}}img{{display:block;width:100%;height:auto;border:1px solid #c6d4de;border-radius:10px}}
</style></head><body><h1>输送线设备故障：规则 + 知识图谱推理过程</h1>{cards}</body></html>"""
    output_path.write_text(content, encoding="utf-8")
    if open_after:
        webbrowser.open(output_path.resolve().as_uri())
    return output_path.resolve()


DEMO_CASES = [
    ("案例1 轴承温升与振动", {"abnormal_vibration", "bearing_temperature_high"}),
    ("案例2 电机电流与温升", {"current_overload", "motor_temperature_high"}),
    ("案例3 皮带速度下降", {"speed_drop", "belt_slip_signal"}),
    ("案例4 安全门联锁", {"emergency_stop", "safety_door_open"}),
    ("案例5 未知症状", {"oil_color_dark", "noise_unknown"}),
]


EVALUATION_CASES = [
    ({"abnormal_vibration", "bearing_temperature_high"}, "bearing_wear"),
    ({"abnormal_vibration", "bearing_temperature_high", "noise_high"}, "bearing_wear"),
    ({"current_overload", "motor_temperature_high"}, "motor_overload"),
    ({"current_overload", "motor_temperature_high", "speed_drop"}, "motor_overload"),
    ({"speed_drop", "belt_slip_signal"}, "belt_tension_insufficient"),
    ({"speed_drop", "belt_slip_signal", "noise_high"}, "belt_tension_insufficient"),
    ({"temperature_signal_missing", "temperature_sensor_offline"}, "temp_sensor_fault"),
    ({"emergency_stop", "safety_door_open"}, "safety_interlock_triggered"),
    ({"abnormal_vibration", "current_overload"}, "coupling_misalignment"),
    ({"abnormal_vibration", "current_overload", "speed_drop"}, "coupling_misalignment"),
    ({"oil_color_dark", "noise_unknown"}, None),
    ({"humidity_high", "display_flicker"}, None),
]


def run_demo(open_visual: bool = True, visual_dir: Path | None = None) -> None:
    print("=" * 68)
    print("输送线设备故障混合推理 Demo")
    print("知识表示：产生式规则 + 知识图谱三元组")
    print("=" * 68)
    visual_dir = visual_dir or Path(__file__).with_name("推理关系图")
    generated: list[Path] = []
    for index, (title, facts) in enumerate(DEMO_CASES, start=1):
        print(f"\n[{title}]")
        print("输入事实：" + ", ".join(sorted(facts)))
        results = diagnose(facts)
        if not results:
            print("诊断结果：知识不足，系统选择不作确定诊断，请人工复核。")
            generated.append(
                save_reasoning_visual(
                    facts,
                    None,
                    visual_dir / f"{index:02d}_{title}.svg",
                    title,
                    open_after=False,
                )
            )
            continue
        best = results[0]
        print(f"规则结论：{best.fault_name}（命中 {best.rule_id}）")
        print("推理解释：" + best.explanation)
        print("影响路径：" + format_path(best.impact_path))
        print("处置建议：" + best.action)
        generated.append(
            save_reasoning_visual(
                facts,
                best,
                visual_dir / f"{index:02d}_{title}.svg",
                title,
                open_after=False,
            )
        )
    print(f"\n已生成 {len(generated)} 张推理关系图：{visual_dir.resolve()}")
    if generated:
        gallery = save_visual_gallery(generated, visual_dir / "推理关系图汇总.html", open_after=open_visual)
        print(f"推理关系图汇总页：{gallery}")
        if open_visual:
            print("已用默认浏览器打开汇总页，可上下滚动查看全部案例。")


def evaluate(repeats: int = 3000) -> dict[str, float]:
    in_domain = [(facts, expected) for facts, expected in EVALUATION_CASES if expected]
    unknown = [(facts, expected) for facts, expected in EVALUATION_CASES if expected is None]

    correct = 0
    for facts, expected in in_domain:
        results = diagnose(facts)
        predicted = results[0].fault_id if results else None
        correct += int(predicted == expected)

    false_alarms = 0
    for facts, _ in unknown:
        false_alarms += int(bool(diagnose(facts)))

    samples_ms: list[float] = []
    benchmark_facts = [facts for facts, _ in EVALUATION_CASES]
    for index in range(repeats):
        facts = benchmark_facts[index % len(benchmark_facts)]
        start = time.perf_counter_ns()
        diagnose(facts)
        samples_ms.append((time.perf_counter_ns() - start) / 1_000_000)

    return {
        "in_domain_accuracy": correct / len(in_domain),
        "coverage": len(in_domain) / len(EVALUATION_CASES),
        "unknown_false_alarm_rate": false_alarms / len(unknown),
        "mean_latency_ms": statistics.fmean(samples_ms),
        "p95_latency_ms": sorted(samples_ms)[int(len(samples_ms) * 0.95) - 1],
        "total_cases": float(len(EVALUATION_CASES)),
    }


def print_evaluation() -> None:
    metrics = evaluate()
    print("测试集：12例（10例知识库内故障，2例知识库外症状）")
    print(f"知识库内准确率：{metrics['in_domain_accuracy']:.1%}")
    print(f"故障知识覆盖率：{metrics['coverage']:.1%}")
    print(f"未知症状误报率：{metrics['unknown_false_alarm_rate']:.1%}")
    print(f"平均推理耗时：{metrics['mean_latency_ms']:.4f} ms")
    print(f"P95 推理耗时：{metrics['p95_latency_ms']:.4f} ms")


FACT_MENU = {
    "1": "abnormal_vibration",
    "2": "bearing_temperature_high",
    "3": "current_overload",
    "4": "motor_temperature_high",
    "5": "speed_drop",
    "6": "belt_slip_signal",
    "7": "temperature_signal_missing",
    "8": "temperature_sensor_offline",
    "9": "emergency_stop",
    "10": "safety_door_open",
}


def interactive(open_visual: bool = True, visual_dir: Path | None = None) -> None:
    print("可选事实：")
    for key, value in FACT_MENU.items():
        print(f"  {key:>2}. {value}")
    selected = input("请输入编号，用逗号分隔：").replace("，", ",").split(",")
    facts = {FACT_MENU[item.strip()] for item in selected if item.strip() in FACT_MENU}
    results = diagnose(facts)
    if not results:
        print("知识不足，未给出确定诊断。")
        path = save_reasoning_visual(
            facts,
            None,
            (visual_dir or Path(__file__).with_name("推理关系图")) / "交互诊断.svg",
            "交互诊断：知识不足",
            open_after=open_visual,
        )
        print(f"推理关系图：{path}")
        return
    best = results[0]
    print(f"诊断：{best.fault_name}（{best.rule_id}）")
    print("路径：" + format_path(best.impact_path))
    print("建议：" + best.action)
    path = save_reasoning_visual(
        facts,
        best,
        (visual_dir or Path(__file__).with_name("推理关系图")) / "交互诊断.svg",
        "交互式设备故障诊断",
        open_after=open_visual,
    )
    print(f"推理关系图：{path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="输送线设备故障混合推理 Demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="运行预设演示")
    group.add_argument("--evaluate", action="store_true", help="运行测试与耗时统计")
    group.add_argument("--interactive", action="store_true", help="交互选择故障事实")
    parser.add_argument("--no-open", action="store_true", help="只生成推理图片，不自动打开浏览器")
    parser.add_argument("--visual-dir", type=Path, help="推理关系图输出目录")
    args = parser.parse_args()

    if args.evaluate:
        print_evaluation()
    elif args.interactive:
        interactive(open_visual=not args.no_open, visual_dir=args.visual_dir)
    else:
        run_demo(open_visual=not args.no_open, visual_dir=args.visual_dir)


if __name__ == "__main__":
    main()
