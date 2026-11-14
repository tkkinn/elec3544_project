import json
import re

items_text = """The finance office estimated a steady increase in throughput across all three sites.
The logistics partner measured an anomaly in the weekly figures during the third quarter; the recorded value was 7 units.
A mid-sized retailer observed an unexpected drop in sensor accuracy while the pilot programme was running.
The analytics unit documented a shift in customer preference compared with the same period a year earlier.
The operations team predicted a reduction in maintenance downtime as part of the routine audit.
A mid-sized retailer observed a minor delay in the delivery schedule before the new policy took effect.
The analytics unit observed a steady increase in throughput while the pilot programme was running, citing a 2.4 percent difference from the baseline.
The field survey crew measured higher than expected energy use during the third quarter.
The marketing team confirmed a shift in customer preference after the upgrade last spring, citing a 240 percent difference from the baseline.
The software vendor announced a reduction in maintenance downtime during the third quarter; the recorded value was 0.9 units.
The finance office flagged a reduction in maintenance downtime after the upgrade last spring, citing a 240 percent difference from the baseline.
A mid-sized retailer estimated a minor delay in the delivery schedule after the upgrade last spring.
The logistics partner measured a shift in customer preference in the northern district, although the sample size was small.
The logistics partner flagged a reduction in maintenance downtime throughout the holiday season; the recorded value was 3.7 units.
The engineering department flagged a change in the sampling procedure despite the budget reduction; the recorded value was 240 units.
A regional hospital predicted improved response times before the new policy took effect; the recorded value was 63 units.
The logistics partner confirmed improved response times as part of the routine audit.
The logistics partner measured a reduction in maintenance downtime during the third quarter; the recorded value was 0.9 units.
Our supplier predicted a steady increase in throughput compared with the same period a year earlier.
The engineering department measured a change in the sampling procedure as part of the routine audit, citing a 48 percent difference from the baseline.
The engineering department documented a steady increase in throughput before the new policy took effect.
The marketing team documented a minor delay in the delivery schedule compared with the same period a year earlier.
The software vendor flagged higher than expected energy use across all three sites.
The climate observatory confirmed a gap in the reporting pipeline across all three sites; the recorded value was 0.9 units.
The logistics partner confirmed a shift in customer preference in the northern district.
The finance office announced a shift in customer preference compared with the same period a year earlier.
The research group observed improved response times after the upgrade last spring; the recorded value was 12 units.
The maintenance crew estimated a minor delay in the delivery schedule as part of the routine audit, citing a 118 percent difference from the baseline.
The climate observatory measured a change in the sampling procedure across all three sites, although the sample size was small.
The finance office estimated a reduction in maintenance downtime compared with the same period a year earlier, although the sample size was small.
A regional hospital flagged a gap in the reporting pipeline despite the budget reduction.
The city council noted a steady increase in throughput as part of the routine audit; the recorded value was 19.5 units.
The engineering department estimated a steady increase in throughput in the northern district, citing a 3.7 percent difference from the baseline.
Our supplier documented an anomaly in the weekly figures throughout the holiday season.
The city council measured a steady increase in throughput compared with the same period a year earlier, although the sample size was small.
The operations team reported an anomaly in the weekly figures across all three sites, citing a 7 percent difference from the baseline.
The operations team announced an unexpected drop in sensor accuracy while the pilot programme was running.
The research group confirmed an anomaly in the weekly figures before the new policy took effect.
The analytics unit documented higher than expected energy use after the upgrade last spring.
The marketing team measured an unexpected drop in sensor accuracy while the pilot programme was running, although the sample size was small.
Our supplier noted a gap in the reporting pipeline during the third quarter; the recorded value was 12 units.
The maintenance crew confirmed a steady increase in throughput across all three sites, although the sample size was small.
The climate observatory predicted higher than expected energy use while the pilot programme was running.
Our supplier announced an anomaly in the weekly figures across all three sites; the recorded value was 19.5 units.
The field survey crew measured a shift in customer preference during the third quarter, citing a 48 percent difference from the baseline.
The software vendor noted a reduction in maintenance downtime throughout the holiday season, although the sample size was small.
The logistics partner flagged an anomaly in the weekly figures despite the budget reduction, citing a 118 percent difference from the baseline.
The marketing team reported a reduction in maintenance downtime before the new policy took effect; the recorded value was 2.4 units.
The field survey crew flagged a gap in the reporting pipeline in the northern district, citing a 240 percent difference from the baseline.
The marketing team confirmed a reduction in maintenance downtime while the pilot programme was running, citing a 7 percent difference from the baseline.
Our supplier noted a shift in customer preference after the upgrade last spring, citing a 2.4 percent difference from the baseline.
The analytics unit reported an anomaly in the weekly figures before the new policy took effect, although the sample size was small.
The maintenance crew flagged an anomaly in the weekly figures during the third quarter, citing a 240 percent difference from the baseline.
Our supplier announced higher than expected energy use across all three sites; the recorded value was 3.7 units.
The analytics unit confirmed higher than expected energy use before the new policy took effect; the recorded value was 3.7 units.
A mid-sized retailer noted a gap in the reporting pipeline throughout the holiday season.
A regional hospital estimated higher than expected energy use in the northern district; the recorded value was 12 units.
The marketing team confirmed a minor delay in the delivery schedule after the upgrade last spring, citing a 7 percent difference from the baseline.
The marketing team predicted a steady increase in throughput after the upgrade last spring.
A mid-sized retailer flagged a reduction in maintenance downtime before the new policy took effect.
The software vendor predicted a steady increase in throughput after the upgrade last spring, citing a 19.5 percent difference from the baseline.
The analytics unit measured a minor delay in the delivery schedule during the third quarter; the recorded value was 48 units.
The climate observatory noted a steady increase in throughput before the new policy took effect, citing a 3.7 percent difference from the baseline.
The climate observatory observed a change in the sampling procedure throughout the holiday season, citing a 63 percent difference from the baseline.
The maintenance crew predicted a gap in the reporting pipeline despite the budget reduction; the recorded value was 63 units.
The analytics unit reported a minor delay in the delivery schedule in the northern district; the recorded value was 7 units.
The operations team estimated higher than expected energy use across all three sites.
The research group estimated an anomaly in the weekly figures throughout the holiday season.
The operations team predicted an unexpected drop in sensor accuracy after the upgrade last spring, citing a 240 percent difference from the baseline.
The marketing team documented a shift in customer preference throughout the holiday season, citing a 7 percent difference from the baseline.
The city council estimated a gap in the reporting pipeline while the pilot programme was running.
The software vendor measured a shift in customer preference during the third quarter, citing a 2.4 percent difference from the baseline.
The engineering department announced a steady increase in throughput while the pilot programme was running; the recorded value was 12 units.
The operations team measured improved response times after the upgrade last spring, although the sample size was small.
The marketing team documented a change in the sampling procedure despite the budget reduction, citing a 63 percent difference from the baseline.
The logistics partner announced a change in the sampling procedure across all three sites.
The research group documented a shift in customer preference during the third quarter; the recorded value was 19.5 units.
The marketing team predicted a shift in customer preference throughout the holiday season, although the sample size was small.
The climate observatory predicted an anomaly in the weekly figures as part of the routine audit.
The engineering department documented a reduction in maintenance downtime before the new policy took effect, although the sample size was small.
The analytics unit observed an unexpected drop in sensor accuracy during the third quarter; the recorded value was 12 units.
The maintenance crew reported an unexpected drop in sensor accuracy compared with the same period a year earlier.
The software vendor confirmed a change in the sampling procedure as part of the routine audit; the recorded value was 0.9 units.
The logistics partner predicted higher than expected energy use compared with the same period a year earlier; the recorded value was 19.5 units.
A mid-sized retailer reported a gap in the reporting pipeline before the new policy took effect, citing a 2.4 percent difference from the baseline.
The maintenance crew confirmed a gap in the reporting pipeline across all three sites, citing a 63 percent difference from the baseline.
The marketing team reported a reduction in maintenance downtime as part of the routine audit, citing a 0.9 percent difference from the baseline.
The maintenance crew noted higher than expected energy use despite the budget reduction, citing a 63 percent difference from the baseline.
The software vendor noted an unexpected drop in sensor accuracy despite the budget reduction, although the sample size was small.
A regional hospital flagged a steady increase in throughput while the pilot programme was running.
A regional hospital documented a minor delay in the delivery schedule throughout the holiday season; the recorded value was 3.7 units.
A mid-sized retailer noted a change in the sampling procedure in the northern district; the recorded value was 12 units.
Our supplier reported an anomaly in the weekly figures before the new policy took effect, citing a 2.4 percent difference from the baseline.
The climate observatory confirmed a shift in customer preference in the northern district.
The marketing team reported a steady increase in throughput during the third quarter; the recorded value was 7 units.
The city council estimated improved response times compared with the same period a year earlier, citing a 2.4 percent difference from the baseline.
The field survey crew confirmed a gap in the reporting pipeline across all three sites, although the sample size was small.
The finance office documented a minor delay in the delivery schedule during the third quarter, citing a 240 percent difference from the baseline.
The operations team predicted a steady increase in throughput while the pilot programme was running; the recorded value was 3.7 units.
A regional hospital confirmed an unexpected drop in sensor accuracy in the northern district."""

ACTIONS = [
    "estimated", "measured", "observed", "documented", "predicted",
    "flagged", "announced", "confirmed", "noted", "reported",
]

OBSERVATIONS = [
    "steady increase in throughput",
    "anomaly in the weekly figures",
    "unexpected drop in sensor accuracy",
    "shift in customer preference",
    "reduction in maintenance downtime",
    "minor delay in the delivery schedule",
    "higher than expected energy use",
    "change in the sampling procedure",
    "improved response times",
    "gap in the reporting pipeline",
]

CONTEXTS = [
    "across all three sites",
    "during the third quarter",
    "while the pilot programme was running",
    "compared with the same period a year earlier",
    "as part of the routine audit",
    "before the new policy took effect",
    "after the upgrade last spring",
    "in the northern district",
    "throughout the holiday season",
    "despite the budget reduction",
    "although the sample size was small",
]

results = []

for line in items_text.strip().split("\n"):
    line = line.strip()
    if not line:
        continue

    # Extract qualifiers after semicolon or "citing" / "although"
    recorded_value = None
    percent_difference = None
    sample_size_note = False

    # Recorded value: "; the recorded value was X units."
    m = re.search(r";\s*the recorded value was ([\d.]+) units\.?$", line)
    if m:
        recorded_value = f"{m.group(1)} units"
        line = line[: m.start()]

    # Percent difference: "citing a X percent difference from the baseline"
    m = re.search(r",?\s*citing a ([\d.]+) percent difference from the baseline\.?$", line)
    if m:
        percent_difference = f"{m.group(1)} percent"
        line = line[: m.start()]

    # Sample size note: ", although the sample size was small" (no semicolon form)
    if ", although the sample size was small" in line:
        sample_size_note = True
        line = line.replace(", although the sample size was small", "")

    line = line.rstrip(".")

    # Actor: up to and including the action verb
    action = None
    actor = None
    for a in ACTIONS:
        # match "action" as word after actor
        m = re.match(rf"^(.*?)\s+{a}\s+(.*)$", line)
        if m:
            actor = m.group(1).strip()
            action = a
            rest = m.group(2).strip()
            break

    if action is None:
        raise ValueError(f"No action found: {line}")

    # Observation
    observation = None
    for o in OBSERVATIONS:
        if o in rest:
            observation = o
            break
    if observation is None:
        raise ValueError(f"No observation found in: {rest}")

    # Context: everything after observation
    after = rest.split(observation, 1)[1].strip().rstrip(".")
    context = after if after else None

    # Normalize actor (strip leading "A " / "The " / "Our " for consistency? Keep as written but store clean name)
    actor_clean = re.sub(r"^(A|An|The|Our)\s+", "", actor, flags=re.IGNORECASE)
    # lowercase first letter for consistency
    actor_clean = actor_clean[0].lower() + actor_clean[1:] if actor_clean else actor_clean

    item = {
        "actor": actor_clean,
        "action": action,
        "observation": observation,
        "context": context,
    }
    if recorded_value:
        item["recorded_value"] = recorded_value
    if percent_difference:
        item["percent_difference_from_baseline"] = percent_difference
    if sample_size_note:
        item["sample_size_note"] = "although the sample size was small"
    # also handle sample size note that came via CONTEXTS after observation (e.g. ", although..." already stripped)
    # Check if context itself was "although the sample size was small" with leading comma handled
    results.append(item)

# Handle cases where sample size note was part of context string like ", although the sample size was small"
# Already handled above by stripping; but also check context field
for r in results:
    ctx = r.get("context") or ""
    if "although the sample size was small" in ctx:
        r["sample_size_note"] = "although the sample size was small"
        new_ctx = ctx.replace(", although the sample size was small", "").replace("although the sample size was small", "").strip().rstrip(",")
        r["context"] = new_ctx if new_ctx else None

print(json.dumps(results, indent=2, ensure_ascii=False))
