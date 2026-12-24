"""Turn a pytest JUnit report into a short Markdown summary for GitHub.

    python scripts/test_summary.py reports/junit.xml
"""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path


def summary(report: Path) -> str:
    if not report.is_file():
        return "## Tests did not run\n\nSee the log of the first failed step.\n"

    suites = ElementTree.parse(report).getroot().findall("testsuite")
    total, failures, errors, skipped = (
        sum(int(suite.get(name, 0)) for suite in suites)
        for name in ("tests", "failures", "errors", "skipped")
    )
    seconds = sum(float(suite.get("time", 0)) for suite in suites)
    broken = failures + errors

    lines = [
        f"## Tests {'failed' if broken else 'passed'}",
        "",
        "| Passed | Failed | Errors | Skipped | Time |",
        "|---|---|---|---|---|",
        f"| {total - broken - skipped} | {failures} | {errors} | {skipped} | {seconds:.1f} s |",
    ]

    if broken:
        lines += ["", "```text"]
        for case in ElementTree.parse(report).iter("testcase"):
            problem = case.find("failure")
            problem = case.find("error") if problem is None else problem
            if problem is not None:
                reason = (problem.get("message") or "").strip().split("\n")[0][:200]
                # A fence in the message must not end this code block.
                reason = reason.replace("```", "'''")
                lines.append(f"{case.get('classname')}::{case.get('name')}")
                lines.append(f"    {reason}")
        lines.append("```")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(summary(Path(sys.argv[1])), end="")
