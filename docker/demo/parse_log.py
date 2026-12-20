"""Parse scripts/train.py stdout (one YAML dict per iteration) for the OmniDrones demo.

Usage:
  parse_log.py fps <log>              mean rollout_fps over iterations 2..N
  parse_log.py check_fps <f1024> <f4096>
  parse_log.py curve <log> [frames_per_iter]   train/stats.return every ~10% of training
  parse_log.py final_return <log>     mean train/stats.return over the last 3 reports
"""
import re
import sys

FLOAT = r"([-+0-9.eE]+)"
RETURN_KEY = "train/stats.return"


def values(path, key):
    # train.py prints one YAML dict per iteration; tqdm output may precede the first key on a line
    pat = re.compile(r"(?<![\w./])" + re.escape(key) + r":\s*" + FLOAT + r"\s*$")
    out = []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = pat.search(line.rstrip())
            if m:
                out.append(float(m.group(1)))
    return out


def main(argv):
    cmd = argv[1]
    if cmd == "fps":
        fps = values(argv[2], "rollout_fps")[1:]
        print(f"{sum(fps) / len(fps):.0f}" if fps else "0")
    elif cmd == "check_fps":
        f1, f4 = float(argv[2]), float(argv[3])
        ratio = f4 / f1 if f1 > 0 else 0.0
        ok = f4 >= 1e5 and ratio >= 2.5
        print(f"{'PASS' if ok else 'FAIL'} (4096 envs {f4:.0f} FPS >= 1e5; 4096/1024 ratio {ratio:.2f} >= 2.5)")
    elif cmd == "curve":
        # env_frames is an int and not printed; count iterations (one rollout_fps per iteration)
        frames_per_iter = float(argv[3]) if len(argv) > 3 else 4096 * 32
        pts = []
        iters = 0
        fps_pat = re.compile(r"(?<![\w./])rollout_fps:\s*" + FLOAT + r"\s*$")
        ret_pat = re.compile(r"(?<![\w./])" + re.escape(RETURN_KEY) + r":\s*" + FLOAT + r"\s*$")
        with open(argv[2], errors="replace") as fh:
            for line in fh:
                if fps_pat.search(line.rstrip()):
                    iters += 1
                m = ret_pat.search(line.rstrip())
                if m:
                    pts.append((iters * frames_per_iter, float(m.group(1))))
        if not pts:
            print("[demo] no train return found")
            return
        step = max(1, len(pts) // 10)
        for i in sorted(set(list(range(0, len(pts), step)) + [len(pts) - 1])):
            print(f"[demo] ~{pts[i][0] / 1e6:6.1f} M frames: train return {pts[i][1]:8.2f}")
    elif cmd == "final_return":
        rets = values(argv[2], RETURN_KEY)[-3:]
        print(f"{sum(rets) / len(rets):.2f}" if rets else "nan")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
