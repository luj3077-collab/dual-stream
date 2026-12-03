# -*- coding: utf-8 -*-
"""一键复现：按顺序跑完所有实验，生成所有图。

用法：
    python run_all.py            # 中文图 + 英文图都跑
    python run_all.py --zh       # 只跑中文
    python run_all.py --en       # 只跑英文
    python run_all.py --quiet    # 安静模式（不打印过程）

依赖：numpy, matplotlib
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# (脚本, 说明, 中/英)
STEPS = [
    ("exp_multiscale.py", "实验1：多时间尺度叠加（中文图）", "zh"),
    ("exp_crossing.py", "实验2：轨迹交叉（中文图）", "zh"),
    ("exp_pressure.py", "实验3：持续压力 vs 突发冲击（中文图）", "zh"),
    ("exp_combined.py", "实验4：联合（中文图）", "zh"),
    ("exp_baseline.py", "实验5：基线对照（中文图）", "zh"),
    ("exp_fair_zh.py", "实验6：公平比较 + recall（中文图）", "zh"),
    ("exp_new_en.py", "英文版：baseline / fair / recall（英文图）", "en"),
    ("exp_all_en.py", "英文版：四个主实验（英文图）", "en"),
    ("exp_ablation.py", "消融实验（输出 ablation.md）", "zh"),
    ("exp_auc_sweep.py", "AUC 上限扫描（输出数值）", "zh"),
    ("exp_fair_compare.py", "公平对照（数值）", "zh"),
    ("exp_recall_compare.py", "recall 对照（数值）", "zh"),
]


def main():
    args = set(sys.argv[1:])
    quiet = "--quiet" in args
    want_zh = "--en" not in args
    want_en = "--zh" not in args

    steps = []
    for script, desc, lang in STEPS:
        if lang == "zh" and not want_zh:
            continue
        if lang == "en" and not want_en:
            continue
        if not os.path.exists(os.path.join(HERE, script)):
            print(f"[跳过] {script} 不存在")
            continue
        steps.append((script, desc))

    if not steps:
        print("没有要跑的脚本")
        return 1

    print(f"共 {len(steps)} 步，开始：")
    start = time.time()
    failed = []
    for i, (script, desc) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {desc}")
        cmd = [sys.executable, os.path.join(HERE, script)]
        r = subprocess.run(cmd, cwd=HERE, capture_output=quiet, text=True)
        if r.returncode != 0:
            failed.append(script)
            print(f"  [FAIL] 失败（exit {r.returncode}）")
            if quiet and r.stderr:
                print(r.stderr[-500:])
        else:
            print("  [OK]")
    elapsed = time.time() - start

    print(f"\n完成：{len(steps) - len(failed)}/{len(steps)} 成功，用时 {elapsed:.1f}s")
    if failed:
        print(f"失败：{failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
