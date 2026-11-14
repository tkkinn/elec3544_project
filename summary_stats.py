#!/usr/bin/env python3
"""Compute summary statistics for the survey/observation dataset."""
import re
from collections import Counter, defaultdict
from statistics import mean, median

RAW = """The field survey crew documented a change in the sampling procedure as part of the routine audit, citing a 63 percent difference from the baseline. The marketing team confirmed an anomaly in the weekly figures as part of the routine audit, although the sample size was small. The operations team predicted an anomaly in the weekly figures in the northern district. The city council estimated a shift in customer preference as part of the routine audit; the recorded value was 63 units. A regional hospital confirmed a gap in the reporting pipeline after the upgrade last spring. The analytics unit noted a shift in customer preference despite the budget reduction, citing a 63 percent difference from the baseline. A mid-sized retailer confirmed a shift in customer preference despite the budget reduction, citing a 12 percent difference from the baseline. The software vendor flagged a reduction in maintenance downtime in the northern district. The engineering department noted a minor delay in the delivery schedule during the third quarter; the recorded value was 0.9 units. The research group measured a steady increase in throughput throughout the holiday season. The research group observed a gap in the reporting pipeline as part of the routine audit; the recorded value was 0.9 units. The city council reported higher than expected energy use across all three sites. A mid-sized retailer reported an anomaly in the weekly figures after the upgrade last spring, citing a 240 percent difference from the baseline. Our supplier announced an unexpected drop in sensor accuracy during the third quarter, citing a 48 percent difference from the baseline. The analytics unit confirmed a minor delay in the delivery schedule before the new policy took effect; the recorded value was 3.7 units. The marketing team flagged a change in the sampling procedure as part of the routine audit; the recorded value was 3.7 units. A regional hospital predicted a shift in customer preference after the upgrade last spring. The engineering department measured higher than expected energy use as part of the routine audit, although the sample size was small. The maintenance crew documented improved response times throughout the holiday season, citing a 3.7 percent difference from the baseline. The marketing team observed higher than expected energy use in the northern district."""

# Split into statements (each ends with a period followed by space or end)
statements = [s.strip() for s in re.split(r'(?<=\.)\s+', RAW) if s.strip()]
# Ensure last statement has no trailing issues
statements = [s for s in statements if s]
print(f"Total statements: {len(statements)}")

actors = [
    "The field survey crew", "The marketing team", "The operations team",
    "The city council", "A regional hospital", "The analytics unit",
    "A mid-sized retailer", "The software vendor", "The engineering department",
    "The research group", "Our supplier", "The maintenance crew",
]

findings = [
    "a change in the sampling procedure",
    "an anomaly in the weekly figures",
    "a shift in customer preference",
    "a gap in the reporting pipeline",
    "a reduction in maintenance downtime",
    "a minor delay in the delivery schedule",
    "a steady increase in throughput",
    "higher than expected energy use",
    "an unexpected drop in sensor accuracy",
    "improved response times",
]

contexts = [
    "as part of the routine audit",
    "in the northern district",
    "after the upgrade last spring",
    "despite the budget reduction",
    "during the third quarter",
    "throughout the holiday season",
    "across all three sites",
    "before the new policy took effect",
]

qualifiers = [
    "although the sample size was small",
]

verbs = [
    "documented", "confirmed", "predicted", "estimated", "noted",
    "flagged", "measured", "observed", "reported", "announced",
]

def find_first(text, options):
    for opt in options:
        if opt in text:
            return opt
    return None

actor_counts = Counter()
finding_counts = Counter()
context_counts = Counter()
qualifier_counts = Counter()
verb_counts = Counter()

pct_values = []
unit_values = []
has_numeric = 0

for s in statements:
    a = find_first(s, actors)
    f = find_first(s, findings)
    c = find_first(s, contexts)
    q = find_first(s, qualifiers)
    # verb: first matching verb after actor phrase
    v = None
    for verb in verbs:
        # match as whole word
        if re.search(rf'\b{verb}\b', s):
            v = verb
            break

    if a: actor_counts[a] += 1
    if f: finding_counts[f] += 1
    if c: context_counts[c] += 1
    if q: qualifier_counts[q] += 1
    if v: verb_counts[v] += 1

    m_pct = re.search(r'citing a ([\d.]+) percent difference', s)
    m_unit = re.search(r'recorded value was ([\d.]+) units', s)
    if m_pct:
        pct_values.append(float(m_pct.group(1)))
        has_numeric += 1
    if m_unit:
        unit_values.append(float(m_unit.group(1)))
        has_numeric += 1

def describe(name, vals):
    if not vals:
        print(f"\n{name}: (none)")
        return
    vals_sorted = sorted(vals)
    print(f"\n{name}:")
    print(f"  n={len(vals)}, values={vals_sorted}")
    print(f"  sum={sum(vals):.4g}, mean={mean(vals):.4g}, median={median(vals):.4g}")
    print(f"  min={min(vals):.4g}, max={max(vals):.4g}, range={max(vals)-min(vals):.4g}")
    # population stdev
    if len(vals) > 1:
        mu = mean(vals)
        var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
        print(f"  sample_sd={var ** 0.5:.4g}")

print("\n=== Actor distribution ===")
for k, v in actor_counts.most_common():
    print(f"  {v:2d}  {k}")
print(f"  unique actors: {len(actor_counts)}")

print("\n=== Finding distribution ===")
for k, v in finding_counts.most_common():
    print(f"  {v:2d}  {k}")
print(f"  unique findings: {len(finding_counts)}")

print("\n=== Context distribution ===")
for k, v in context_counts.most_common():
    print(f"  {v:2d}  {k}")
print(f"  unique contexts: {len(context_counts)}")

print("\n=== Qualifier distribution ===")
for k, v in qualifier_counts.most_common():
    print(f"  {v:2d}  {k}")
if not qualifier_counts:
    print("  (none)")

print("\n=== Reported-action (verb) distribution ===")
for k, v in verb_counts.most_common():
    print(f"  {v:2d}  {k}")
print(f"  unique verbs: {len(verb_counts)}")

describe("Percent differences (from baseline)", pct_values)
describe("Recorded unit values", unit_values)

all_numeric = pct_values + unit_values
describe("All numeric values combined (mixed units — informational only)", all_numeric)

print("\n=== Coverage ===")
print(f"  statements with a numeric value: {has_numeric} / {len(statements)} ({100*has_numeric/len(statements):.0f}%)")
print(f"  statements without a numeric value: {len(statements) - has_numeric}")
print(f"  statements with small-sample qualifier: {sum(qualifier_counts.values())}")

# Cross-tab: actor x finding (top pairs)
print("\n=== Actor × Finding pairs ===")
pairs = []
for i, s in enumerate(statements, 1):
    a = find_first(s, actors)
    f = find_first(s, findings)
    pairs.append((a, f))
pair_counts = Counter(pairs)
for (a, f), c in pair_counts.most_common():
    if c > 1:
        print(f"  {c}x  {a} → {f}")
print(f"  (unique pairs: {len(pair_counts)}; {sum(1 for c in pair_counts.values() if c > 1)} pairs repeat)")

# Percent value frequency
print("\n=== Percent value frequencies ===")
for k, v in Counter(pct_values).most_common():
    print(f"  {v}x  {k}")
print("\n=== Unit value frequencies ===")
for k, v in Counter(unit_values).most_common():
    print(f"  {v}x  {k}")
