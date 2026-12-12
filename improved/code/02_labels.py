"""Block 2: task exposure labels E0 to E3.

The authors labelled each O*NET task with OpenAI's GPT-4o and the rubric of Appendix A (PAPER lines 335 to 348;
rubric in rubric_appendix_A.txt, extracted from PDF pages 43 and 44). Their labels are not published.

This script builds the prompt for each task, sends it to a client, and parses the answer. Two clients:
  - StubClient: returns a label from a fixed rule or a given file. Used by the tests. Never calls a model.
  - OpenAIClient: the real call, written for a holder of an OpenAI key. It is NEVER called in this build
    (paid calls are outside the improvement). The model name and temperature are switches.
A third route: --labels-file, a CSV of labels the authors (or anyone) already made (soc, task_id, label).

Usage: python3 02_labels.py --tasks ../out/tasks.csv --out ../out/labels.csv --labels-file FILE
       python3 02_labels.py --tasks ../out/tasks.csv --out ../out/labels.csv --client stub
       python3 02_labels.py --tasks ... --client openai --model gpt-4o --temperature 0   (paid; not run here)
"""
import argparse
import os
import re
import sys

import pandas as pd


def read_table(path, **kw):
    """Read a CSV; a first line starting with '#' (the MADE UP header of test files) is skipped."""
    with open(path) as f:
        first = f.readline()
    return pd.read_csv(path, skiprows=1 if first.startswith("#") else 0, **kw)

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ("E0", "E1", "E2", "E3")


def build_prompt(occupation, task, template_path=None, rubric_path=None):
    template = open(template_path or os.path.join(HERE, "prompt_task_exposure.txt")).read()
    template = "\n".join(l for l in template.split("\n") if not l.startswith("#"))
    rubric = open(rubric_path or os.path.join(HERE, "rubric_appendix_A.txt")).read().strip()
    return template.replace("{RUBRIC}", rubric).replace("{OCCUPATION}", occupation).replace("{TASK}", task).strip()


def parse_label(text):
    """First E0 to E3 token in the answer; None if there is none (counted and reported)."""
    m = re.search(r"\bE\s*([0-3])\b", text or "")
    return f"E{m.group(1)}" if m else None


class StubClient:
    """For tests only: label = rule(task text). Never calls a model."""

    def __init__(self, rule=None):
        self.rule = rule or (lambda prompt: "E0")

    def complete(self, prompt):
        return self.rule(prompt)


class OpenAIClient:
    """The real call. Not run in this build. Needs the openai package and OPENAI_API_KEY."""

    def __init__(self, model="gpt-4o", temperature=0.0):
        import openai  # noqa: F401  (not installed here on purpose)

        self.client = openai.OpenAI()
        self.model, self.temperature = model, temperature

    def complete(self, prompt):
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, messages=[{"role": "user", "content": prompt}]
        )
        return r.choices[0].message.content


def label_tasks(tasks, client, occupation_titles=None):
    out = []
    for row in tasks.itertuples(index=False):
        occ = (occupation_titles or {}).get(row.soc, row.soc)
        ans = client.complete(build_prompt(occ, row.task))
        out.append((row.soc, row.task_id, parse_label(ans), ans))
    return pd.DataFrame(out, columns=["soc", "task_id", "label", "raw_answer"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels-file", default=None)
    ap.add_argument("--client", choices=["stub", "openai"], default=None)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--temperature", type=float, default=0.0)
    a = ap.parse_args()
    tasks = read_table(a.tasks)
    if a.labels_file:
        lab = read_table(a.labels_file)
        lab = tasks[["soc", "task_id"]].merge(lab[["soc", "task_id", "label"]], on=["soc", "task_id"], how="left")
    elif a.client == "stub":
        lab = label_tasks(tasks, StubClient())
    elif a.client == "openai":
        lab = label_tasks(tasks, OpenAIClient(a.model, a.temperature))
    else:
        sys.exit("give --labels-file or --client")
    bad = lab["label"].isna() | ~lab["label"].isin(LABELS)
    print(f"tasks\t{len(lab)}\nunparsed_or_missing\t{int(bad.sum())}")
    lab.to_csv(a.out, index=False)


if __name__ == "__main__":
    sys.exit(main())
