#!/usr/bin/env python3
"""Read-only preflight for the formal interpretation workflow."""

from __future__ import annotations

import argparse
import ast
import csv
import os
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def within(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"out-of-scope path: {resolved}")
    return resolved


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve(strict=True)
    if root != Path("/data/szhao_data/03_xijun"):
        raise SystemExit(f"unexpected project root: {root}")
    steps_path = within(args.steps, root)
    output = within(args.output, root)
    rows = list(csv.DictReader(steps_path.open(encoding="utf-8"), delimiter="\t"))
    if not rows:
        raise SystemExit("empty interpretation step table")

    report: list[dict[str, object]] = []
    seen: set[str] = set()
    failures = 0
    for row in rows:
        step = row["step_id"]
        if step in seen:
            raise SystemExit(f"duplicate step_id: {step}")
        seen.add(step)
        script_text = row["script"]
        script_status = "not_applicable"
        syntax_status = "not_applicable"
        legacy_literal = "not_applicable"
        if script_text:
            script = within(root / script_text, root)
            if not script.is_file() or script.is_symlink():
                script_status = "missing_or_symlink"
                failures += 1
            else:
                script_status = "regular_file"
                text = script.read_text(encoding="utf-8")
                # The preflight implementation necessarily names the legacy
                # token it is searching for; do not treat that self-reference
                # as a workflow dependency.
                if step == "preflight":
                    legacy_literal = "not_applicable"
                else:
                    legacy_literal = "present" if "/03_Bacterial" in text else "absent"
                try:
                    ast.parse(text, filename=str(script))
                    syntax_status = "pass"
                except SyntaxError:
                    syntax_status = "fail"
                    failures += 1
                if legacy_literal == "present":
                    failures += 1

        output_text = row["main_output"]
        output_status = "not_applicable"
        if output_text:
            target = within(root / output_text, root)
            if target.is_symlink():
                output_status = "symlink_refused"
                failures += 1
            elif target.exists():
                output_status = "present"
            else:
                output_status = "absent_rebuildable"

        report.append(
            {
                "step_id": step,
                "reproducibility_state": row["reproducibility_state"],
                "script_status": script_status,
                "syntax_status": syntax_status,
                "legacy_03_Bacterial_literal": legacy_literal,
                "formal_output_status": output_status,
                "dependency": row["depends_on"],
                "environment": row["environment"],
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(report[0])
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=output.parent, delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(report)
        temporary = Path(handle.name)
    os.replace(temporary, output)
    marker = output.with_name("INTERPRETATION_WORKFLOW_PREFLIGHT_COMPLETE")
    marker.write_text("PASS\n" if failures == 0 else "FAIL\n", encoding="utf-8")
    print(f"steps\t{len(rows)}")
    print(f"failures\t{failures}")
    print(f"report\t{output}")
    if failures:
        raise SystemExit("interpretation workflow preflight failed")


if __name__ == "__main__":
    main()
