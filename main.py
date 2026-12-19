"""Run the experiments and regenerate every figure and table in the README.

python main.py          all three parts
python main.py 1        only Part 1 (Part 3 needs the results of Part 2)
"""
import sys

import matplotlib

matplotlib.use("Agg")

from part1_image_processing import report_experiment as part1
from part2_baseline import report_experiment as part2
from part3_bovw import report_experiment as part3


if __name__ == "__main__":
    parts = {"1": part1, "2": part2, "3": part3}
    for number in sys.argv[1:] or parts:
        print(f"Running Part {number}")
        parts[number].run_report()
