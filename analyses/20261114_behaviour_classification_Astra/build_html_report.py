# ruff: noqa: E501
# Embedded HTML, CSS and JavaScript keep their native formatting.
"""Package frozen findings as an offline HTML report without refitting any model.

The generated Japanese final-report translation stays under ignored _outputs.
Repository code, source documents and original figure labels remain English.
The Data report starter requires Node, which is unavailable in this environment;
this export uses the existing Python environment and preserves reviewed PNGs.
"""

import argparse
import base64
import csv
import html
import json
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt
from runtime import FIGURES, HERE, OUT, TABLES, json_write, now, provenance, sha

FOLDER = OUT / "report"
CSS = """
:root{--ink:#17323b;--muted:#566b72;--accent:#116b66;--line:#d7e3e3;--soft:#edf5f3}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:28px}
body{margin:0;color:var(--ink);background:#f4f7f7;font:16px/1.85 'Yu Gothic UI',
'Yu Gothic','Meiryo',system-ui,sans-serif}a{color:var(--accent);text-underline-offset:3px}
button{font:inherit;cursor:pointer}.skip{position:absolute;left:10px;top:-60px}
.skip:focus{top:10px;background:white;padding:12px;z-index:10}
aside{position:fixed;inset:0 auto 0 0;width:240px;padding:35px 24px;background:#173b42;
color:white;overflow-y:auto}.brand{font-size:23px;letter-spacing:.12em;font-weight:700}
aside small{color:#bdd3d5;font-size:12px}nav{display:grid;gap:5px;margin-top:30px}
nav a{color:#d5e7e7;padding:7px 10px;text-decoration:none;font-size:14px;border-radius:6px}
nav a:hover,nav a:focus,nav a.active{color:white;background:#2a555b}
.side-note{margin-top:30px;font-size:12px;color:#b9d0d2}
main{max-width:1120px;margin-left:240px;padding:50px 52px 90px;background:white;min-height:100vh}
header{border-bottom:2px solid var(--accent);padding-bottom:28px;margin-bottom:32px}
.eyebrow{color:var(--accent);font-size:12px;font-weight:700;letter-spacing:.13em}
h1{font-size:clamp(27px,3vw,42px);line-height:1.45;margin:12px 0 15px;letter-spacing:-.025em}
.byline{font-size:13px;color:var(--muted)}h2{font-size:25px;line-height:1.55;margin:0 0 22px}
h3{font-size:19px;line-height:1.6}p{margin:0 0 18px}section{padding-top:35px;margin-bottom:35px}
section+section{border-top:1px solid var(--line)}.intro{font-size:17px}
.summary-table td:first-child{font-weight:bold;width:55px}.summary-table td:nth-child(2){width:190px}
.table-scroll{overflow:auto;max-width:100%;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:12px 13px}
th{background:var(--soft);font-weight:600}td{min-width:90px}.muted{color:var(--muted);font-size:13px}
.caveat{border-left:3px solid #b88943;padding:12px 17px;margin:22px 0;background:#fcf8f0;font-size:14px}
.sources-inline{font-size:12px;margin:12px 0}.sources-inline a{margin-right:10px}
figure{margin:28px 0;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:white}
figure img{display:block;width:100%;height:auto}figcaption{border-top:1px solid var(--line);padding:18px 21px;
background:#f8fbfa;font-size:14px}.figure-number{font-size:11px;letter-spacing:.06em;color:var(--accent)}
figcaption p{margin:5px 0 9px}.figure-evidence{font-size:11px;overflow-wrap:anywhere}
details{border:1px solid var(--line);padding:15px 19px;margin:18px 0;border-radius:6px}
summary{cursor:pointer;font-weight:600}details[open]>summary{margin-bottom:18px}
details figure{margin:20px 0}details figure:last-child{margin-bottom:0}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:22px}.actions button,.download{
background:white;color:var(--accent);border:1px solid var(--line);border-radius:5px;padding:7px 12px;
text-decoration:none;font-size:13px}.actions button:hover,.download:hover{background:var(--soft)}
.downloads{display:flex;flex-wrap:wrap;gap:9px}.source-list{display:grid;gap:12px;margin-top:24px}
.source-row{padding:14px 0;border-top:1px solid var(--line);overflow-wrap:anywhere}
code{font-family:Consolas,monospace;font-size:.9em;background:#eff3f3;padding:2px 4px;overflow-wrap:anywhere}
li{margin:8px 0}.appendix{font-size:14px}.appendix h1{font-size:26px}.appendix h2{font-size:21px;margin-top:26px}
.appendix h3{font-size:17px}.appendix pre{overflow:auto}.source-hash{font:10px/1.7 Consolas,monospace;color:#60777d}
footer{border-top:2px solid var(--line);padding-top:20px;color:var(--muted);font-size:12px}
@media(min-width:1500px){main{margin-left:calc(240px + (100vw - 1500px)/2)}}
@media(max-width:800px){aside{position:static;width:auto;padding:18px 20px}nav{display:flex;overflow-x:auto;
gap:6px;margin-top:15px}nav a{white-space:nowrap;padding:5px 8px}.side-note{display:none}
main{margin:0;padding:28px 20px 60px}h2{font-size:22px}section{padding-top:24px}
th,td{padding:10px;font-size:13px}.summary-table td:nth-child(2){min-width:130px}figcaption{padding:14px}}
@media print{aside,.actions,.downloads,.download,.skip{display:none!important}body,main{background:white}
main{margin:0!important;padding:0;max-width:none;font-size:11pt}section{break-before:auto}
figure{break-inside:avoid}h2,h3{break-after:avoid}details{border:0;padding:0}a{color:inherit}
.table-scroll{overflow:visible}.appendix{font-size:9pt}img{max-height:220mm;object-fit:contain}}
"""
SCRIPT = """
const allDetails = [...document.querySelectorAll('details')];
document.querySelector('#expand-all').addEventListener('click', () => allDetails.forEach(x => x.open = true));
document.querySelector('#collapse-all').addEventListener('click', () => allDetails.forEach(x => x.open = false));
document.querySelector('#print-report').addEventListener('click', () => window.print());
let previousOpen = [];
addEventListener('beforeprint', () => { previousOpen = allDetails.map(x => x.open); allDetails.forEach(x => x.open = true); });
addEventListener('afterprint', () => allDetails.forEach((x, i) => x.open = previousOpen[i]));
const navLinks = [...document.querySelectorAll('nav a')];
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) navLinks.forEach(a => a.classList.toggle('active', a.hash === '#' + e.target.id));
  }), {rootMargin: '-5% 0px -70% 0px'});
  document.querySelectorAll('main > section').forEach(section => observer.observe(section));
}
"""


def escaped(value):
    return html.escape(str(value), quote=True)


def paragraphs(values):
    return "".join(f"<p>{escaped(value)}</p>" for value in values)


def table(headers, rows, css=""):
    head = "".join(f"<th scope='col'>{escaped(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escaped(value)}</td>" for value in row) + "</tr>" for row in rows
    )
    return (
        f"<div class='table-scroll'><table class='{css}'><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


class AuditParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.images = []
        self.external_assets = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a":
            self.links.append(attrs.get("href", ""))
        if tag == "img":
            self.images.append(attrs)
        if tag in ("img", "script", "link"):
            address = attrs.get("src", attrs.get("href", ""))
            if address and not address.startswith(("data:", "#")):
                self.external_assets.append(address)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    translation = FOLDER / "report_ja.json"
    content = json.loads(translation.read_text(encoding="utf-8"))
    with (TABLES / "figure_manifest.csv").open(encoding="utf-8", newline="") as source:
        figures = {row["figure"]: row for row in csv.DictReader(source)}
    required_figures = [key for section in content["sections"] for key in section["figures"]]
    assert len(required_figures) == len(set(required_figures)) == 21
    assert set(required_figures) == set(figures) == set(content["captions"])
    artifact = FOLDER / "report.html"
    if args.publish:
        publish(artifact)
        return

    sources = [
        HERE / "FINDINGS.md",
        HERE / "COMPARISON.md",
        TABLES / "bout_exclusion_audit.csv",
        OUT / "results/claims.csv",
        OUT / "results/comparison_with_jingyi.csv",
        TABLES / "primary_recording_metrics.csv",
        TABLES / "figure_manifest.csv",
        TABLES / "interpretation_alternatives.csv",
        TABLES / "progress_report_revisions.csv",
        OUT / "comparison/recording_comparison.csv",
        OUT / "preflight/input_inventory.csv",
    ]
    for figure in figures.values():
        for stem in figure["source_tables"].split("|"):
            source = TABLES / f"{stem}.csv"
            if source not in sources:
                sources.append(source)
    source_ids = {source: f"source-{i + 1}" for i, source in enumerate(sources)}
    checks = json.loads((OUT / "checks/final_checks.json").read_text())
    assert checks["all_commands_succeeded"]
    assert json.loads((OUT / "checks/result_validation_final.json").read_text())["all_passed"]
    nav = [("overview", content["ui"]["text_01"])]
    nav += [(section["id"], section["nav"]) for section in content["sections"]]
    nav += [
        ("interpretation", content["ui"]["text_02"]),
        ("revisions", content["ui"]["text_03"]),
        ("methods", content["ui"]["text_04"]),
        ("evidence", content["ui"]["text_05"]),
    ]
    parts = [
        "<!doctype html><html lang='ja'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{escaped(content['title'])} | Astra</title><style>{CSS}</style></head><body>",
        content["ui"]["text_06"],
        content["ui"]["text_07"],
        "".join(f"<a href='#{key}'>{escaped(label)}</a>" for key, label in nav),
        content["ui"]["text_08"],
        "<main><header><div class='eyebrow'>INDEPENDENT ANALYSIS · MEDAKA 3D</div>",
        f"<h1>{escaped(content['title'])}</h1><p class='byline'>{escaped(content['subtitle'])}</p>",
        content["ui"]["text_09"],
        content["ui"]["text_10"],
        content["ui"]["text_11"],
        paragraphs(content["summary"]),
        content["ui"]["text_12"],
        table(
            [content["ui"]["text_13"], content["ui"]["text_14"], content["ui"]["text_15"]],
            content["verdicts"],
            "summary-table",
        ),
        content["ui"]["text_16"],
    ]
    figure_number = 0
    for section in content["sections"]:
        parts.append(f"<section id='{section['id']}'><h2>{escaped(section['title'])}</h2>")
        parts.append(paragraphs(section["paragraphs"]))
        parts.append(
            "<p class='sources-inline'>"
            + " ".join(
                "".join(
                    [
                        "<a href='#source-",
                        f"{number}",
                        content["ui"]["text_17"],
                        f"{number}",
                        "]</a>",
                    ]
                )
                for number in section["sources"]
            )
            + "</p>"
        )
        parts.append(f"<p class='caveat'>{escaped(section['caveat'])}</p>")
        for index, key in enumerate(section["figures"]):
            if index == 1:
                parts.append(
                    "".join(
                        [
                            content["ui"]["text_18"],
                            f"{len(section['figures']) - 1}",
                            content["ui"]["text_19"],
                        ]
                    )
                )
            figure_number += 1
            row = figures[key]
            links = " · ".join(
                f"<a href='#{source_ids[TABLES / (stem + '.csv')]}'>{escaped(stem)}</a>"
                for stem in row["source_tables"].split("|")
            )
            parts.append(
                f"<figure id='fig-{key}'><img loading='eager' decoding='async' "
                f"src='{data_url(FIGURES / (key + '.png'), 'image/png')}' "
                f"alt='{escaped(content['captions'][key])}'><figcaption>"
                f"<div class='figure-number'>FIGURE {figure_number:02d}</div>"
                f"<p>{escaped(content['captions'][key])}</p>"
                f"<div class='figure-evidence'>Source: {links}<br>"
                f"{escaped(row['limitation'])}</div></figcaption></figure>"
            )
        if len(section["figures"]) > 1:
            parts.append("</details>")
        parts.append("</section>")

    parts += [
        content["ui"]["text_20"],
        table(
            [content["ui"]["text_21"], content["ui"]["text_22"], content["ui"]["text_23"]],
            content["alternatives"],
        ),
        content["ui"]["text_24"],
        content["ui"]["text_25"],
        "".join(f"<li>{escaped(value)}</li>" for value in content["revisions"]),
        content["ui"]["text_26"],
        content["ui"]["text_27"],
        "".join(f"<li>{escaped(value)}</li>" for value in content["methods"]),
        content["ui"]["text_28"],
        content["ui"]["text_29"],
        content["ui"]["text_30"],
        content["ui"]["text_31"],
        content["ui"]["text_32"],
        "".join(f"<li>{escaped(value)}</li>" for value in content["limitations"]),
        content["ui"]["text_33"],
        content["ui"]["text_34"],
    ]
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    for number, document in enumerate((HERE / "FINDINGS.md", HERE / "COMPARISON.md"), 1):
        rendered = md.render(document.read_text(encoding="utf-8"))
        rendered = rendered.replace("<table>", "<div class='table-scroll'><table>").replace(
            "</table>", "</table></div>"
        )
        parts.append(
            "".join(
                [
                    "<details class='appendix'><summary>[",
                    f"{number}",
                    "] ",
                    f"{document.name}",
                    content["ui"]["text_35"],
                    f"{rendered}",
                    "</div></details>",
                ]
            )
        )
    parts.append("<div class='source-list'>")
    for number, source in enumerate(sources, 1):
        mime = "text/csv;charset=utf-8" if source.suffix == ".csv" else "text/plain;charset=utf-8"
        parts.append(
            f"<div class='source-row' id='source-{number}'><strong>[{number}] {escaped(source.name)}</strong> "
            f"<a class='download' download='{escaped(source.name)}' href='{data_url(source, mime)}'>Download</a>"
            f"<div class='source-hash'>SHA256 {sha(source)}</div></div>"
        )
    parts += [
        content["ui"]["text_36"],
        content["ui"]["text_37"],
        f"</main><script>{SCRIPT}</script></body></html>",
    ]
    rendered = "".join(parts)
    audit = AuditParser()
    audit.feed(rendered)
    assert len(audit.ids) == len(set(audit.ids))
    assert len(audit.images) == 21 and all(image.get("alt") for image in audit.images)
    assert all(image["src"].startswith("data:image/png;base64,") for image in audit.images)
    assert not audit.external_assets
    assert all(link[1:] in audit.ids for link in audit.links if link.startswith("#"))
    checkpoint = json.loads((OUT / "results/independent_checkpoint.json").read_text())
    unchanged = []
    for item in checkpoint["files"]:
        path = Path(item["relative"])
        normalized = path.as_posix()
        if normalized == "_outputs/results/claims.csv" or any(
            normalized.startswith(prefix)
            for prefix in (
                "_outputs/results/tables/",
                "_outputs/results/figures/",
                "_outputs/results/evaluations/",
                "_outputs/models/graphs/",
            )
        ):
            assert sha(HERE / path) == item["sha256"], f"Frozen source changed: {path}"
            unchanged.append(normalized)
    receipt = {
        "generated_at_utc": now(),
        "report_language": "ja",
        "figure_language": "en",
        "format_only": True,
        "new_dependencies": False,
        "external_assets": [],
        "embedded_figures": len(audit.images),
        "download_sources": len(sources),
        "frozen_numeric_files_unchanged": len(unchanged),
        "sources": [{"path": str(p.relative_to(HERE)), "sha256": sha(p)} for p in sources],
        "fallback": "Node is unavailable; Python packages already installed render static HTML",
    }
    with provenance("astra_html_report", FOLDER) as record:
        record.input("translation", translation, sha256=sha(translation))
        for source in sources:
            record.input(source.name, source, sha256=sha(source))
        for key in figures:
            source = FIGURES / (key + ".png")
            record.input(key, source, sha256=sha(source))
        artifact.write_text(rendered, encoding="utf-8")
        receipt["html_sha256"] = sha(artifact)
        record.output("html_report", artifact, sha256=sha(artifact))
        json_write(FOLDER / "report_receipt.json", receipt)
    print("Created", artifact, "bytes", artifact.stat().st_size, "figures", len(audit.images))


def publish(artifact):
    from medaka3d import load_paths

    receipt = json.loads((FOLDER / "report_receipt.json").read_text())
    assert sha(artifact) == receipt["html_sha256"]
    assert (FOLDER / "visual_check.json").exists()
    root = (load_paths().work_dir / "analyses/behaviour_classification/Astra").resolve()
    files = {
        artifact: root / "report.html",
        HERE / "build_html_report.py": root / "code/build_html_report.py",
    }
    for source in FOLDER.glob("*.json"):
        if source.name != "html_publication_receipt.json":
            files[source] = root / "evidence/html_report" / source.name
    export = {"published_at_utc": now(), "files": []}
    with provenance("astra_html_report_publication", root / "evidence/html_report") as record:
        for source, target in files.items():
            assert target.resolve().is_relative_to(root)
            checksum = sha(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha(target) != checksum:
                    raise RuntimeError(
                        "Preserving conflicting published HTML artifact: " + str(target)
                    )
            else:
                with target.open("xb") as writer:
                    writer.write(source.read_bytes())
            assert sha(target) == checksum
            export["files"].append({"path": str(target), "sha256": checksum})
            record.input(source.name, source, sha256=checksum)
            record.output(source.name, target, sha256=checksum)
    json_write(FOLDER / "html_publication_receipt.json", export)
    print("Published and verified", len(files), "HTML report artifacts at", root)


if __name__ == "__main__":
    main()
