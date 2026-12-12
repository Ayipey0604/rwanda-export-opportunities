import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent

STAGES = [
    ("Trade Bloc Cleaning", "src/clean_trade_blocs.py"),
    ("RCA Calculation", "src/calculate_rca.py"),
    ("Product Proximity", "src/product_proximity.py"),
    ("Product Density", "src/calculate_density.py"),
    ("Market Analysis", "src/analyse_markets.py"),
    ("Export Recommendation", "src/recommender.py"),
    ("Research Visualisations", "src/visualisations.py"),
    ("HS4 RCA", "src/calculate_rca_hs4.py"),
    ("HS4 Proximity", "src/product_proximity_hs4.py"),
    ("HS4 Density", "src/calculate_density_hs4.py"),
    ("EAC Comparison", "src/compare_eac_hs4.py"),
    ("HS4 Market Analysis", "src/analyse_markets_hs4.py"),
    ("HS4 Recommendations", "src/recommender_hs4.py")
]


def run_stage(name, script):

    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    path = ROOT / script

    if not path.exists():
        raise FileNotFoundError(path)

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, str(path)],
        cwd=ROOT,
        check=True
    )

    duration = time.perf_counter() - start

    print(f"\nStatus: COMPLETED")
    print(f"Execution time: {duration:.2f} seconds")

    return duration


def main():

    print("=" * 70)
    print("RWANDA EXPORT OPPORTUNITIES")
    print("BIG DATA ANALYTICS PIPELINE")
    print("=" * 70)

    print(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")

    start = time.perf_counter()
    results = []

    try:

        for name, script in STAGES:

            duration = run_stage(name, script)

            results.append((name, duration))

    except (subprocess.CalledProcessError, FileNotFoundError) as error:

        print("\nPIPELINE FAILED")
        print(error)
        sys.exit(1)

    total = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 70)

    for name, duration in results:

        print(f"{name:<30} {duration:>10.2f} seconds")

    print("-" * 70)
    print(f"Total execution time: {total:.2f} seconds")
    print(f"Completed stages: {len(results)}/{len(STAGES)}")
    print(f"Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")

    print("\nPIPELINE COMPLETED SUCCESSFULLY")

    print("\nLaunch the dashboard using:")
    print("python -m streamlit run app.py")


if __name__ == "__main__":
    main()