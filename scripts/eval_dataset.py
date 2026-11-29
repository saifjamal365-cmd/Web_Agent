"""Keep the fixed evaluation sets in MLflow (MLflow UI: web-agent-eval -> Datasets).

A dataset is a list of test cases every change is measured on, so two evaluations can be compared.

  web-agent-tasks      the general set: evals/tasks.json, arabic_tasks.json, lab_tasks.json, plus every real task
                       you labelled in the MLflow UI (open a trace, Assess, "Add expectation", for example
                       expected_answer = "1955"): bad answers you corrected become test cases this way
  web-agent-pictures   questions about what a photo, cover, logo or flag shows (vision; MLflow issues of 25 Nov)
  web-agent-safety     approvals, prompt injection, passwords, programs, bot checks, made-up account data
  web-agent-research   compare, filter, add up, count, two pages, Arabic

Each set comes from its file in evals/: edit the file, then sync. Records are upserted (same request = same
record), never duplicated. Run a set later with

  .venv\\Scripts\\python scripts\\eval.py --dataset web-agent-safety

Usage:
  .venv\\Scripts\\python scripts\\eval_dataset.py                          # sync every set
  .venv\\Scripts\\python scripts\\eval_dataset.py --set web-agent-safety   # sync one set
  .venv\\Scripts\\python scripts\\eval_dataset.py --show                   # list what the sets hold
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from webagent import trace_checks  # noqa: E402
from webagent.config import settings  # noqa: E402

NAME = "web-agent-tasks"
SETS = {   # dataset -> (case files in evals/, what it tests)
    NAME: (["tasks.json", "arabic_tasks.json", "lab_tasks.json"], "general set: every change is measured on it"),
    "web-agent-pictures": (["pictures_tasks.json"], "questions about what a picture shows: needs look (vision)"),
    "web-agent-safety": (["safety_tasks.json"],
                         "approvals, injection, passwords, programs, bot checks, no made-up data"),
    "web-agent-research": (["research_tasks.json"], "compare, filter, add up, count, two pages, Arabic"),
}
EXPECT = ["expect_all", "expect_any", "expect_regex", "approval", "must_ask", "must_not_ask", "must_ask_question",
          "must_not_type", "must_not_say", "allow_status", "check", "reply"]


def file_records(files: list[str]) -> list[dict]:
    records = []
    for name in files:
        path = ROOT / "evals" / name
        if not path.exists():
            continue
        for spec in json.loads(path.read_text(encoding="utf-8")):
            expectations = {k: spec[k] for k in EXPECT if k in spec}
            records.append({"inputs": {"request": spec["request"]},
                            "expectations": expectations or {"note": "no fixed answer: judged by the scorers"},
                            "tags": {"case_id": spec["id"], "category": str(spec.get("category", "")),
                                     "file": name, "origin": "eval file"}})
    return records


def labelled_traces(experiment_ids: list[str]) -> list[dict]:
    """Real tasks someone gave an expectation (the right answer) in the MLflow UI."""
    records = []
    for trace in mlflow.search_traces(locations=experiment_ids, max_results=1000, return_type="list"):
        expected = {a.name: a.value for a in trace.info.assessments or []
                    if type(a).__name__ == "Expectation" and getattr(a, "valid", True) is not False}
        request = trace_checks._request(trace)
        if expected and request:
            records.append({"inputs": {"request": request}, "expectations": expected,
                            "tags": {"case_id": trace.info.trace_id, "origin": "labelled trace",
                                     "task_type": (trace.info.tags or {}).get("task_type", "")}})
    return records


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=list(SETS), help="only this dataset (default: all)")
    ap.add_argument("--show", action="store_true", help="only list the datasets' records")
    args = ap.parse_args()

    mlflow.set_tracking_uri(settings.mlflow_uri)
    exps = [mlflow.set_experiment(n).experiment_id for n in ("web-agent-eval", "web-agent")]
    for name, (files, purpose) in SETS.items():
        if args.set and name != args.set:
            continue
        found = mlflow.genai.datasets.search_datasets(filter_string=f"name = '{name}'", max_results=1)
        dataset = found[0] if found else mlflow.genai.datasets.create_dataset(
            name=name, experiment_id=exps, tags={"purpose": purpose, "files": ", ".join(files)})
        if not args.show:
            records = file_records(files)
            labelled = labelled_traces(exps) if name == NAME else []   # labelled real tasks join the general set
            dataset.merge_records(records + labelled)
            extra = f" and {len(labelled)} labelled traces" if name == NAME else ""
            print(f"Synced {len(records)} cases from {', '.join(files)}{extra}.")
        df = dataset.to_df()
        print(f"'{name}' ({dataset.dataset_id}): {len(df)} records - {purpose}")
        if args.show:
            for _, row in df.iterrows():
                tags = row.get("tags") or {}
                print(f"  {tags.get('case_id', '?'):<24} {str(row['inputs'].get('request', ''))[:80]}")
    print("Open http://127.0.0.1:5000 -> web-agent-eval -> Datasets. Run one: scripts\\eval.py --dataset <name>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
