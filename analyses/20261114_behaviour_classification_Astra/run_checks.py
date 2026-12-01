"""Run scoped final checks and preserve actual commands, outputs and exit codes."""

import subprocess
import sys

from runtime import HERE, OUT, json_write, now, sha


def main():
    repo = HERE.parents[1]
    stamp = now().replace(":", "").replace(".", "").replace("+", "_")
    base = OUT / "checks" / ("final_" + stamp)
    base.mkdir(parents=True, exist_ok=False)
    commands = {
        "ruff": [sys.executable, "-B", "-m", "ruff", "check", "--no-cache", str(HERE)],
        "ruff_format": [
            sys.executable,
            "-B",
            "-m",
            "ruff",
            "format",
            "--no-cache",
            "--check",
            str(HERE),
        ],
        "pytest": [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-q",
            "-ra",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(base / "pytest_tmp"),
            str(HERE / "test_science.py"),
            "tests/test_cohort.py",
            "tests/test_review_identity.py",
        ],
        "git_status": ["git", "status", "--short"],
    }
    receipt = {"started_at_utc": now(), "checks": {}, "full_pytest_suite_run": False}
    for name, command in commands.items():
        log = base / (name + ".txt")
        with log.open("w", encoding="utf-8") as output:
            completed = subprocess.run(
                command, cwd=repo, stdout=output, stderr=subprocess.STDOUT, check=False
            )
        receipt["checks"][name] = {
            "command": command,
            "exit_code": completed.returncode,
            "log": str(log.relative_to(HERE)),
            "sha256": sha(log),
        }
        print(name, "exit", completed.returncode, flush=True)
        print(log.read_text(encoding="utf-8"), flush=True)
    receipt["finished_at_utc"] = now()
    receipt["source_sha256"] = {p.name: sha(p) for p in HERE.glob("*.py")}
    receipt["notebook_sha256"] = sha(HERE / "analysis.ipynb")
    receipt["all_commands_succeeded"] = all(v["exit_code"] == 0 for v in receipt["checks"].values())
    json_write(OUT / "checks/final_checks.json", receipt)
    if not receipt["all_commands_succeeded"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
