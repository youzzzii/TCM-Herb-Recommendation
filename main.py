"""运行离线实验，并汇总报告中的表格。"""

import argparse
from pathlib import Path
import sys, subprocess

base = Path(__file__).resolve().parent


def run(script, *args):
    print(f"运行 {script}", flush=True)
    subprocess.run(
        [sys.executable, str(base / script), *map(str, args)], cwd=base, check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        nargs="?",
        default=Path("Herb_Recommendation_2026"),
        help="包含 data 子目录的官方项目根目录",
    )
    parser.add_argument(
        "--tower",
        action="store_true",
        help="同时重训课程双塔，需要官方源码、名称特征及 PyTorch",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="只从已保存的参考数据重建汇总表，无需课程数据",
    )
    args = parser.parse_args()
    if args.tables_only:
        run("tables.py", "reference")
    else:
        root = args.root.resolve()
        if not (root / "data/train_interactions.csv").is_file():
            parser.error("请指定包含 data/train_interactions.csv 的课程目录")
        for script in [
            "fusion.py",
            "restricted.py",
            "sensitivity.py",
            "alpha.py",
            "distribution.py",
        ] + (["tower.py"] if args.tower else []):
            run(script, root)
        run("tables.py", "results", *(["--tower"] if args.tower else []))
        run("verify.py", *(["--tower"] if args.tower else []))
