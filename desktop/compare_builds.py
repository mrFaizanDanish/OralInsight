"""Do the standalone builds read photos like the tested app? Usage: compare_builds.py REFERENCE_URL NAME=URL ..."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
PHOTOS = sorted((ROOT / "sample_photos").glob("*.*")) + sorted((ROOT / "test_photos_extra").glob("*.*"))


def ask(url, path):
    answer = httpx.post(f"{url}/api/analyse", files={"photo": path.read_bytes()}, timeout=600)
    answer.raise_for_status()
    return answer.json()


def medical(answer):
    items = lambda kind: {item["fdi"]: (item["findings"], item["confidence"]) for item in answer[kind]}
    return items("teeth"), items("gaps"), answer["whole"], answer["default_fdi"], answer["suggestions"], answer["side_uncertain"], answer["jaw_uncertain"]


def main():
    reference, *builds = sys.argv[1:]
    builds = dict(build.split("=", 1) for build in builds)
    same, moved, scores = dict.fromkeys(builds, 0), dict.fromkeys(builds, 0.0), dict.fromkeys(builds, 0.0)
    with ThreadPoolExecutor(len(builds) + 1) as pool:
        for path in PHOTOS:
            first, *others = pool.map(lambda url: ask(url, path), [reference, *builds.values()])
            for name, other in zip(builds, others):
                if medical(first) == medical(other):
                    same[name] += 1
                    for a, b in zip(first["teeth"], other["teeth"]):
                        moved[name] = max(moved[name], *(abs(x - y) for x, y in zip(a["box"], b["box"])))
                        scores[name] = max(scores[name], abs(a["score"] - b["score"]))
                else:
                    print("DIFFERENT", name, path.name, [(a, b) for a, b in zip(medical(first), medical(other)) if a != b][:1])
    for name in builds:
        print(f"{name}: {same[name]} of {len(PHOTOS)} photos with the same teeth, gaps, findings, confidence and suggestions; "
              f"largest difference in a box {moved[name]:.4f} px, in a score {scores[name]:.6f}")
    return int(any(count != len(PHOTOS) for count in same.values()))


if __name__ == "__main__":
    sys.exit(main())
