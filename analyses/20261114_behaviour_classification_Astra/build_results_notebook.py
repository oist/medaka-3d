"""Build and execute a result-reading notebook in a fresh project Python kernel."""

import argparse
import os
import subprocess
import sys

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient
from runtime import HERE, OUT, json_write, now, provenance, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    notebook_path = HERE / "analysis.ipynb"
    preflight_copy = OUT / "registration/v1/analysis_preflight.ipynb"
    if not preflight_copy.exists():
        preflight_copy.write_bytes(notebook_path.read_bytes())
    if not args.draft and not (OUT / "results/independent_checkpoint.json").exists():
        raise RuntimeError("Final notebook requires a complete independent-results checkpoint")
    notebook = nbformat.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "display_name": "medaka-3d project Python",
        "language": "python",
        "name": "python3",
    }
    md = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    status = (
        "Interim: calculations still running" if args.draft else "Completed independent analysis"
    )
    notebook.cells = [
        md(
            f"# Independent behavior classification: Astra\n\n**{status}.** "
            "This notebook reads the saved numerical outputs and figures; the adjacent Python "
            "Scripts perform the calculations; synthetic data do not replace real fish. "
            "See README.md for the registered design and AMENDMENTS.md for all changes."
        ),
        code(
            "from pathlib import Path\nimport json\n\nimport pandas as pd\n"
            "from IPython.display import Image, Markdown, display\n\n"
            "here = Path.cwd()\n"
            "results = here / '_outputs/results' "
            "if (here / '_outputs/results').exists() else here\n"
            "evidence = here / '_outputs' "
            "if (here / '_outputs/preflight').exists() else here / 'evidence'\n"
            "tables = results / 'tables'\nfigures = results / 'figures'\n"
            "pd.set_option('display.max_columns', 12)\n"
            "registration_path = evidence / 'registration/v1/registration.json'\n"
            "registration = json.loads(registration_path.read_text())\n"
            "print('Registered at UTC:', registration['registered_at_utc'])\n"
            "print('Run:', registration['run_label'])\n"
            "progress_path = results / 'execution_progress.json'\n"
            "progress = json.loads(progress_path.read_text()) if progress_path.exists() "
            "else {'status': 'See publication_manifest.json'}\n"
            "display(pd.DataFrame([progress]))"
        ),
        md(
            "## Input eligibility\n\nTwenty-seven C34 chains were inventoried. Twelve recordings "
            "have full identity review and a BORIS file; nine have target annotations. G_1 has "
            "Ready/Jerk only and is not an eligible negative or fresh holdout. K_1_2 uses the "
            "corrected BORIS commit 4f95aef. The manifest pins input locations and SHA256 values."
        ),
        code(
            "inventory = pd.read_csv(evidence / 'preflight/input_inventory.csv')\n"
            "display(inventory[['short_id', 'chain_exists', 'full_id_pass', 'boris_exists',\n"
            "                   'boris_has_target_labels', 'split']])"
        ),
        md(
            "## Primary detection results\n\nAP is computed separately for each recording. "
            "Chance is the target prevalence on the same usable frames. Trials, not days, "
            "are independent biological units. A recording without usable positives has undefined "
            "AP. Thresholds are fixed using training-trial out-of-fold scores; test false-interval "
            "rates need not equal the 0.5-per-pair-minute training target."
        ),
        code(
            "primary = pd.read_csv(tables / 'primary_recording_metrics.csv')\n"
            "columns = ['recording', 'method', 'average_precision', 'chance_prevalence',\n"
            "           'detected_bouts', 'evaluable_bouts', 'false_intervals_per_pair_minute']\n"
            "for target, pair in [('quick_circle', 'FM'), ('attack', 'MM')]:\n"
            "    display(Markdown('### ' + target.replace('_', ' ').title() + ' (' + pair + ')'))\n"
            "    selected = primary[(primary.target == target) & (primary.pair_type == pair)]\n"
            "    display(selected[columns].round(5))"
        ),
        md(
            "## Excluded annotated bouts\n\nThe complete source-bout audit retains pre-300-second, "
            "identity, pose, missing-node, speed-context, range, generic-annotation overlap and "
            "unspecified-partner losses. One K_1_3 wrap has an unresolved partner. The table below "
            "includes these losses rather than silently removing them."
        ),
        code(
            "display(pd.read_csv(tables / 'bout_exclusion_totals.csv'))\n"
            "audit = pd.read_csv(tables / 'bout_exclusion_audit.csv')\n"
            "losses = audit.groupby(['family', 'primary_reason'], dropna=False).size()\n"
            "display(losses.rename('bouts').reset_index())"
        ),
        md(
            "## Figures\n\nEach figure has one stated claim. Sources and limitations are embedded "
            "below and available in figure_manifest.csv. Figures are exported as PNG, PDF and SVG."
        ),
        code(
            "manifest = pd.read_csv(tables / 'figure_manifest.csv')\n"
            "for row in manifest.itertuples():\n"
            "    display(Markdown('### ' + row.claim))\n"
            "    display(Image(filename=str(figures / (row.figure + '.png')), width=800))\n"
            "    display(Markdown('Source tables: `' + row.source_tables + '`. ' + row.limitation))"
        ),
        md(
            "## Interpretation limits and access history\n\n"
            "All-distance PCA and null-model structure "
            "do not establish a fixed inventory of biological maneuvers. Pre-fill points already "
            "include upstream processing. Vocabulary and trial are strongly confounded. Literal "
            "narrow labels cannot evaluate the same contrasts in all trios. Three trios and one "
            "primary unseen trio do not establish population-wide failure.\n\n"
            "A2 threshold transfer, A4 target-priority overlap, A6 male-order PCA and "
            "A8 prevalence standardization are post-test exploratory diagnostics. "
            "These remain separate from the frozen primary analysis. A broad commit "
            "lookup accidentally exposed collaborator design/code before fitting; that code was "
            "not imported or used. The specified numerical comparison outputs are opened only "
            "after the independent checkpoint. No automatic-ID benchmark was performed on E/G, "
            "and the progress report was not edited."
        ),
        code(
            "comparison = results / 'comparison_with_jingyi.csv'\n"
            "if comparison.exists():\n"
            "    display(pd.read_csv(comparison))\n"
            "else:\n"
            "    print('Jingyi numerical comparison is pending; no invented comparison values.')"
        ),
    ]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in (
        "JUPYTER_RUNTIME_DIR",
        "JUPYTER_DATA_DIR",
        "JUPYTER_CONFIG_DIR",
        "IPYTHONDIR",
        "MPLCONFIGDIR",
    ):
        directory = OUT / "notebook_runtime" / key.lower()
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    nbformat.write(notebook, notebook_path)
    for arguments in (["check", "--no-cache", "--select", "I", "--fix"], ["format", "--no-cache"]):
        subprocess.run(
            [sys.executable, "-B", "-m", "ruff", *arguments, str(notebook_path)],
            cwd=HERE,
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
    client = NotebookClient(notebook, km=manager, timeout=180)
    with provenance("astra_results_notebook", OUT / "checks") as record:
        record.input("figure_manifest", OUT / "results/tables/figure_manifest.csv")
        try:
            client.execute(cwd=str(HERE), env=env)
        finally:
            manager.shutdown_kernel(now=True)
        nbformat.write(notebook, notebook_path)
        record.output("executed_notebook", notebook_path, sha256=sha(notebook_path))
    json_write(
        OUT / "checks/results_notebook_execution.json",
        {
            "executed_at_utc": now(),
            "draft": args.draft,
            "fresh_project_kernel": True,
            "cell_count": len(notebook.cells),
            "sha256": sha(notebook_path),
            "status": "executed_top_to_bottom",
        },
    )
    print(
        "Executed",
        len(notebook.cells),
        "cells in a fresh project kernel; draft =",
        args.draft,
        flush=True,
    )


if __name__ == "__main__":
    main()
