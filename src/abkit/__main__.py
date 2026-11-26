"""python -m abkit   — validate every method by simulation, then analyse an example experiment."""
import pandas as pd

from abkit.report import analyze, example_experiment
from abkit.simulate import cuped_check, many_metrics, peeking, power_check, ratio_check, srm_scenario
from abkit.stats import obrien_fleming_bounds

pd.set_option("display.width", 140)


def main() -> None:
    print("== planned sample size (4% conversion, +10% relative lift), 2,000 simulated experiments")
    print("  ", power_check())
    print("\n== peeking at 10 looks, 4,000 simulations each")
    print("   O'Brien-Fleming |z| bounds:", obrien_fleming_bounds(10).round(2).tolist())
    print("   no effect: ", peeking(lift=0.0))
    print("   +8% lift:  ", peeking(lift=0.08))
    print("\n== CUPED with last month's revenue (correlation 0.7), 1,000 simulations")
    print("  ", cuped_check())
    print("\n== revenue per session, A/A, 1,000 simulations")
    print("  ", ratio_check())
    print("\n== broken logging: treatment loses its least engaged 5% (no real effect)")
    print("  ", srm_scenario())
    print("\n== 10 metrics, no real effect anywhere, 2,000 simulations")
    print("  ", many_metrics())
    print("\n== example: new upgrade checkout flow (true: +10% conversion, +4% revenue)")
    r = analyze(example_experiment())
    print(f"   SRM p={r['srm_p']:.3f}: {r['verdict']}")
    print(r["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
