import re
import xml.etree.ElementTree as ET

LANGUAGE_CLASS = {"Python": {"Interpreted"}, "JavaScript": {"Interpreted"}, "Java": {"Compiled"},
                  "C": {"Compiled", "Memory-Unsafe"}, "C++": {"Compiled", "Memory-Unsafe"}}
NOT_LANGUAGE_SPECIFIC = "Not Language-Specific"


def load_catalog(xml_path):
    root = ET.parse(xml_path).getroot()
    ns = root.tag.split("}")[0] + "}"
    cat = {}
    for w in root.iter(ns + "Weakness"):
        ap = w.find(ns + "Applicable_Platforms")
        langs = [l.get("Name") or l.get("Class") for l in (ap.findall(ns + "Language") if ap is not None else [])]
        parents = [int(r.get("CWE_ID")) for r in w.iter(ns + "Related_Weakness")
                   if r.get("Nature") == "ChildOf" and r.get("View_ID") == "1000"]
        cat[int(w.get("ID"))] = dict(kind="Weakness", name=w.get("Name"), status=w.get("Status"), langs=langs, parents=parents)
    for c in root.iter(ns + "Category"):
        members = [int(m.get("CWE_ID")) for m in c.iter(ns + "Has_Member")]
        cat[int(c.get("ID"))] = dict(kind="Category", name=c.get("Name"), status=c.get("Status"), langs=[], parents=[], members=members)
    for v in root.iter(ns + "View"):
        members = [int(m.get("CWE_ID")) for m in v.iter(ns + "Has_Member")]
        cat[int(v.get("ID"))] = dict(kind="View", name=v.get("Name"), status=v.get("Status"), langs=[], parents=[], members=members)
    return cat


def cwe_id(label):
    m = re.fullmatch(r"\s*(?:cwe[-_ ]?)?0*(\d+)\s*", str(label), flags=re.I)
    return int(m.group(1)) if m else None


class Rules:
    def __init__(self, cat, target):
        self.cat, self.target = cat, target
        self.classes = LANGUAGE_CLASS.get(target, set())
        self._memo = {}

    def decide(self, label):
        i = cwe_id(label)
        if i is None:
            return False, "R1", f"label `{label}` is not a CWE identifier"
        return self._decide_id(i, depth=0)

    def _decide_id(self, i, depth):
        if i in self._memo:
            return self._memo[i]
        e = self.cat.get(i)
        if e is None:
            r = (False, "R1", f"CWE-{i} is not in the catalog")
        elif e["status"] in ("Deprecated", "Obsolete"):
            r = (False, "R2", f"{e['kind']} with Status={e['status']}")
        elif e["kind"] in ("Category", "View"):
            votes = [self._decide_id(m, depth + 1)[0] for m in e["members"] if m in self.cat and self.cat[m]["kind"] == "Weakness"]
            keep = bool(votes) and sum(votes) * 2 >= len(votes)
            r = (keep, "R2", f"{e['kind']} without platforms; {sum(votes)}/{len(votes)} member weaknesses kept")
        else:
            langs = e["langs"]
            if NOT_LANGUAGE_SPECIFIC in langs:
                r = (True, "R3", f"Applicable_Platforms lists `{NOT_LANGUAGE_SPECIFIC}`")
            elif self.target in langs or (set(langs) & self.classes):
                hit = self.target if self.target in langs else "/".join(sorted(set(langs) & self.classes))
                r = (True, "R4", f"Applicable_Platforms lists `{hit}`")
            elif langs:
                r = (False, "R5", f"Applicable_Platforms lists only `{'; '.join(langs)}`, not {self.target}")
            else:
                anc = self._nearest_declared_ancestor(i)
                if anc is None:
                    r = (True, "R6", "no platforms and no ancestor with platforms; kept")
                else:
                    k, rule, why = self._decide_id(anc, depth + 1)
                    r = (k, "R6", f"no platforms; inherits CWE-{anc} ({rule}: {why})")
        self._memo[i] = r
        return r

    def _nearest_declared_ancestor(self, i, seen=None):
        seen = seen or set()
        for p in self.cat.get(i, {}).get("parents", []):
            if p in seen:
                continue
            seen.add(p)
            pe = self.cat.get(p)
            if pe and pe["kind"] == "Weakness" and pe["langs"]:
                return p
            a = self._nearest_declared_ancestor(p, seen)
            if a is not None:
                return a
        return None
