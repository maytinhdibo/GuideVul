import argparse
import collections
import glob
import json
import os
import xml.etree.ElementTree as ET

from cwe_rules import Rules, cwe_id, load_catalog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_PATH = os.path.join(ROOT, "data/cwec_v4.20.xml")
RULE_FIELD = {"R1": "label", "R2": "Status / Has_Member", "R3": "Applicable_Platforms", "R4": "Applicable_Platforms",
              "R5": "Applicable_Platforms", "R6": "ChildOf (View 1000)"}


def decision_name(keep, rule):
    return "none" if rule == "R1" else ("keep" if keep else "drop")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def catalog_version(path):
    for _, element in ET.iterparse(path, events=("start",)):
        return element.get("Version")


def target_cwes(target_data):
    found = set()
    for path in glob.glob(os.path.join(target_data, "fold*", "train.jsonl")):
        for row in read_jsonl(path):
            i = cwe_id(row.get("cwe") or "")
            if i is not None and int(row["label"]) == 1:
                found.add(i)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--level", choices=("applicable", "targetcwe"), default="applicable")
    parser.add_argument("--target", default="Python")
    parser.add_argument("--target_data", default=os.path.join(ROOT, "data", "target", "python"))
    parser.add_argument("--source")
    parser.add_argument("--out")
    parser.add_argument("--decisions")
    args = parser.parse_args()

    functions = read_jsonl(args.labels)
    kept, rules_used, dropped, records = [], collections.Counter(), collections.Counter(), []
    if args.level == "applicable":
        if not os.path.exists(CATALOG_PATH):
            parser.error("CWE catalog not found at %s (see README)" % CATALOG_PATH)
        version = catalog_version(CATALOG_PATH)
        rules = Rules(load_catalog(CATALOG_PATH), args.target)
        for f in functions:
            labels = f["cwe"] or [None]
            decisions = [rules.decide(label or "") for label in labels]
            names = [decision_name(k, rule) for k, rule, _ in decisions]
            keep = any(n in ("keep", "none") for n in names)
            for label, (k, rule, why), name in zip(labels, decisions, names):
                rules_used[(rule, name)] += 1
                records.append({"id": f["id"], "cwe": label, "decision": name, "rule": rule, "field": RULE_FIELD[rule],
                                "reason": why, "catalog": version, "target": args.target})
            if keep:
                kept.append(f["id"])
            else:
                dropped[", ".join(str(x) for x in f["cwe"])] += 1
        print("level applicable | target %s | catalog %s (version %s)" % (args.target, CATALOG_PATH, version))
        print("label decisions: " + ", ".join("%s %s %d" % (r, k, n) for (r, k), n in sorted(rules_used.items())))
        if args.decisions:
            os.makedirs(os.path.dirname(os.path.abspath(args.decisions)), exist_ok=True)
            with open(args.decisions, "w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print("wrote %d label decisions to %s" % (len(records), args.decisions))
    else:
        wanted = target_cwes(args.target_data)
        for f in functions:
            if {cwe_id(x) for x in f["cwe"] if x} & wanted:
                kept.append(f["id"])
        print("level targetcwe | target CWEs %s" % ", ".join("CWE-%03d" % i for i in sorted(wanted)))
    n_vul = sum(int(f["label"]) == 1 for f in functions)
    kept_set = set(kept)
    kept_vul = sum(int(f["label"]) == 1 for f in functions if f["id"] in kept_set)
    print("functions %d (%d vulnerable) | kept %d (%d vulnerable) | dropped %d" % (
        len(functions), n_vul, len(kept), kept_vul, len(functions) - len(kept)))
    for labels, n in dropped.most_common(10):
        print("  dropped %4d  %s" % (n, labels))

    if args.out:
        if not args.source:
            parser.error("--out needs --source")
        rows, seen = [], set()
        for split in ("train", "val", "test"):
            path = os.path.join(args.source, split + ".jsonl")
            if not os.path.exists(path):
                continue
            for row in read_jsonl(path):
                if row["id"] in kept_set and row["id"] not in seen:
                    seen.add(row["id"])
                    rows.append(row)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("wrote %d functions to %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
