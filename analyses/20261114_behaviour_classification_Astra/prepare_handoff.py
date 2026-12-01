"""Execute only preflight checks and an inventory notebook before approval."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
import uuid
from datetime import UTC, datetime, timedelta, timezone

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient
from preflight import HERE, REPO, digest

from medaka3d.provenance import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook-only", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads((HERE / "config.toml").read_text())
    assert not config["analysis"]["allow_test_analysis"]
    assert not config["analysis"]["allow_jingyi_comparison"]
    out = HERE / "_outputs" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in (
        "JUPYTER_RUNTIME_DIR",
        "JUPYTER_DATA_DIR",
        "JUPYTER_CONFIG_DIR",
        "IPYTHONDIR",
        "MPLCONFIGDIR",
    ):
        location = HERE / "_outputs" / "notebook_runtime" / key.lower()
        location.mkdir(parents=True, exist_ok=True)
        env[key] = str(location)
        os.environ[key] = str(location)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    checks = {}
    if args.notebook_only:
        previous = json.loads((HERE / "STATUS.json").read_text())
        checks = previous["checks"]
        assert checks["training_contracts"]["exit_code"] == 0
        assert checks["pytest_scope"]["exit_code"] == 0
    # A unique, checked path avoids pytest deleting another run's temporary directory.
    temporary = out / ("pytest_" + uuid.uuid4().hex[:8])
    assert temporary.resolve().is_relative_to(HERE.resolve()) and not temporary.exists()
    commands = {
        "training_contracts": [sys.executable, "-B", str(HERE / "check_training_inputs.py")],
        "pytest_scope": [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "tests/test_cohort.py",
            "tests/test_review_identity.py",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(temporary),
        ],
    }
    if args.notebook_only:
        commands = {}
    with provenance("astra_preflight_handoff", out) as prov:
        for source in ("README.md", "config.toml", "prepare_handoff.py"):
            prov.input(source, HERE / source, sha256=digest(HERE / source))
        for name, command in commands.items():
            result = subprocess.run(
                command, cwd=REPO, env=env, text=True, capture_output=True, check=False
            )
            log = out / f"{name}.txt"
            log.write_text(result.stdout + result.stderr, encoding="utf-8")
            checks[name] = {"exit_code": result.returncode, "log": str(log.relative_to(HERE))}
            prov.output(name, log, sha256=digest(log))
            print(name, "exit", result.returncode, flush=True)
            if result.returncode:
                raise RuntimeError(f"Check failed; inspect {log}")

        notebook = nbformat.v4.new_notebook()
        notebook.metadata.kernelspec = {
            "display_name": "medaka-3d project Python",
            "language": "python",
            "name": "python3",
        }
        notebook.cells = [
            nbformat.v4.new_markdown_cell(
                "# Astra: input inventory and design proposal\n\n"
                "**Awaiting the requested design approval.** This notebook displays only "
                "input eligibility and training input contracts. No behavior hypothesis, "
                "test performance, or collaborator numerical comparison has been evaluated. "
                "See README.md and config.toml for the complete proposed design."
            ),
            nbformat.v4.new_code_cell(
                "import sys\n"
                "from pathlib import Path\n"
                "import tomllib\n"
                "import pandas as pd\n\n"
                "sys.dont_write_bytecode = True\n"
                "here = Path.cwd()\n"
                "repo = here.parents[1]\n"
                "expected_python = repo / '.venv' / 'Scripts' / 'python.exe'\n"
                "assert Path(sys.executable).resolve() == expected_python.resolve()\n"
                "config = tomllib.loads((here / 'config.toml').read_text())\n"
                "assert not config['analysis']['allow_test_analysis']\n"
                "assert not config['analysis']['allow_jingyi_comparison']\n"
                "print('Interpreter:', sys.executable)\n"
                "print('Status:', config['analysis']['status'])"
            ),
            nbformat.v4.new_markdown_cell(
                "## Recording eligibility\n\n"
                "All 27 specified chains are present. Twelve recordings have a complete "
                "ID-pass and a BORIS file; nine contain target labels. G_1 files contain "
                "Ready/Jerk rather than the target behaviors, so they are not a verified "
                "negative or a usable fresh behavior holdout. File presence does not prove "
                "exhaustive behavioral annotation."
            ),
            nbformat.v4.new_code_cell(
                "inventory = pd.read_csv(here / '_outputs/preflight/input_inventory.csv')\n"
                "columns = ['short_id', 'chain_exists', 'full_id_pass', 'boris_exists',\n"
                "           'boris_has_target_labels', 'target_evaluation_candidate', 'split']\n"
                "inventory[columns].fillna(False)"
            ),
            nbformat.v4.new_markdown_cell(
                "## Existing-loader contracts: training recordings only\n\n"
                "Reused the existing identity adapter. Checked the review CSV checksum, "
                "position-to-C34 matches, exact swap replay, node/frame order and camera "
                "clocks. These are input checks, not validation of a tracking method. "
                "E_1 and G_1 automatic identity accuracy was not scored."
            ),
            nbformat.v4.new_code_cell(
                "contracts = pd.read_csv(\n"
                "    here / '_outputs/training_input_checks/training_contract_checks.csv')\n"
                "contracts[['recording', 'frames', 'package_match_fraction',\n"
                "           'swap_replay_matches_segments',\n"
                "           'first_frame_at_or_after_300s',\n"
                "           'max_cross_camera_clock_difference_s']]"
            ),
            nbformat.v4.new_markdown_cell(
                "## Next step and limits\n\n"
                "Obtain the single design/dependency approval, then freeze a timestamped "
                "registration before test analysis. The main limits are three trios, no "
                "fresh annotated holdout, disputed P_1_2 identity, previously processed "
                "pre-fill nodes, and incomplete negative annotation evidence. A broad "
                "commit lookup accidentally exposed collaborator design/code material; "
                "the access limitation is recorded in README.md. That code is not used."
            ),
        ]
        notebook_path = HERE / "analysis.ipynb"
        nbformat.write(notebook, notebook_path)
        for lint_arguments in (
            ["check", "--no-cache", "--select", "I", "--fix"],
            ["format", "--no-cache"],
        ):
            subprocess.run(
                [sys.executable, "-B", "-m", "ruff", *lint_arguments, str(notebook_path)],
                cwd=REPO,
                env=env,
                check=True,
                capture_output=True,
            )
        notebook = nbformat.read(notebook_path, as_version=4)
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [
            sys.executable,
            "-B",
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
        client = NotebookClient(notebook, km=manager, timeout=120)
        try:
            client.execute(cwd=str(HERE), env=env)
        finally:
            manager.shutdown_kernel(now=True)
        nbformat.write(notebook, notebook_path)
        prov.output("executed_notebook", notebook_path, sha256=digest(notebook_path))
        checks["notebook"] = {"status": "fresh_kernel_executed", "path": "analysis.ipynb"}
        print("Inventory notebook executed in a fresh project kernel", flush=True)
        for name, args in {
            "ruff": ["check", "--no-cache", str(HERE)],
            "ruff_format": ["format", "--check", "--no-cache", str(HERE)],
        }.items():
            result = subprocess.run(
                [sys.executable, "-B", "-m", "ruff", *args],
                cwd=REPO,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            log = out / f"{name}.txt"
            log.write_text(result.stdout + result.stderr, encoding="utf-8")
            checks[name] = {"exit_code": result.returncode, "log": str(log.relative_to(HERE))}
            prov.output(name, log, sha256=digest(log))
        now = datetime.now(UTC)
        status = {
            "run_label": "Astra",
            "proposal_prepared_at_utc": now.isoformat(),
            "proposal_prepared_at_jst": now.astimezone(timezone(timedelta(hours=9))).isoformat(),
            "status": "awaiting_user_design_approval",
            "design_approved": False,
            "design_registered": False,
            "test_results_computed": False,
            "jingyi_numerical_comparison_started": False,
            "hypotheses_H1_to_H6": "not_tested",
            "checks": checks,
            "checks_not_run": ["full pytest suite", "behavior calculations", "Infomap"],
            "dependencies_installed": False,
            "independence_limitation": "Broad commit diff exposed design/code; see README.",
        }
        status_path = HERE / "STATUS.json"
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        prov.output("status", status_path, sha256=digest(status_path))


if __name__ == "__main__":
    main()
