import json
import sys

path = sys.argv[1]
rows = [json.loads(line) for line in open(path)]
bad = [
    r for r in rows if r["gold"] != r["pred"] and r["gold"].lower() == r["pred"].lower()
]
print(path, "->", len(bad), "case-only mismatches")
