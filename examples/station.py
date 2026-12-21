"""Check one local station offline. No controller or network is involved."""
from pathlib import Path

from we_robot.commissioning import camera, load, calibrated_geometry

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--no-depth", action="store_true")
    p.add_argument("--geometry", action="store_true", help="Also load the fitted model and joint corrections")
    args = p.parse_args()
    try:
        _, env, _ = load(args.directory, depth=not args.no_depth)
        if args.geometry:
            calibrated_geometry(args.directory, env)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        p.error(str(exc))
    print("Offline format checks passed. Calibration and motion remain untested.")
