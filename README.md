# ScienceCUA

[![Project Page](https://img.shields.io/badge/Project_Page-ScienceCUA-007EC6?style=flat-square)](https://deepautonomy-ai.github.io/ScienceCUA-website/)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A%202611.03238-B31B1B?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2611.03238)
[![Benchmark Environment](https://img.shields.io/badge/Benchmark_Environment-Hugging_Face-FFD21E?style=flat-square&logo=huggingface)](https://huggingface.co/lidaiqiang/ScienceBoard_Verified_Env)

**Resource-to-Skill Construction for Scientific Computer Use Agents**

Turn scientific software documentation into reusable Skills and queryable References.

The static paper website and local preview instructions are available in
[`website/`](website/README.md).

<a name="overview"></a>

## 🧭 Overview

ScienceCUA equips computer-use agents with scientific software expertise through
Resource-to-Skill construction and execution-guided skill self-evolution.

The Resource-to-Skill stage builds an initial knowledge library directly from
PDF and HTML software documentation. It organizes source content into traceable
evidence, discovers supported tasks, infers operational trajectories, and
abstracts them into reusable **Skills**. In parallel, it organizes shared
knowledge, such as command catalogs, syntax rules, parameter constraints, and
shortcuts, into queryable **References**.

![ScienceCUA framework: Resource-to-Skill construction and execution-guided skill self-evolution.](assets/method.png)

<a name="quick-start"></a>

## 🚀 Quick Start

Requires Python 3.11 or newer and access to a model API that supports tool calling.
Installation and startup have been verified on Windows with Python 3.12.

From PowerShell:

```powershell
git clone https://github.com/DeepAutonomy-AI/ScienceCUA.git
cd ScienceCUA
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-local.ps1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), then:

1. Enter the target software, version, and platform.
2. Configure your model API endpoint, model name, protocol, and API key.
3. Supply a PDF/HTML file or URL, or search for documentation and select a source.
4. Start construction, inspect the results, and export the Skills and References.

Automatic discovery requires a working web-search API. You can also supply
files or URLs directly.

Generated entries and audit files are saved under `output/`. Source captures and
run state are stored under `data/`. Both directories are local and excluded from Git.

<a name="release-scope"></a>


<a name="scienceboard-verified"></a>

## 🧪 ScienceBoard-Verified

[`ScienceBoard-Verified/`](ScienceBoard-Verified/) provides an audited, cleaned,
and reproducible subset of the [ScienceBoard](https://github.com/OS-Copilot/ScienceBoard)
VM benchmark (**168 tasks** across 6 scientific applications), together with the
minimal evaluator and runtime stability fixes required to run them reliably.

Starting from the 169 VM tasks in official ScienceBoard, **ScienceBoard-Verified**
removes 1 invalid task (`ChimeraX/D-03`), replaces 1 defective task
(`Lean/B-07` → `Lean/E-03`), and applies verified fixes to 51 existing tasks
across instructions, evaluators, step budgets, and VM initialization:

| Application | Domain | Tasks | Original Issues & Verified Fixes |
| :--- | :--- | :---: | :--- |
| **Celestia** | Astronomy | 33 | **Issues**: `A-02` phrased 20x slower as `-20x slower` (ambiguous direction); `C-06`/`C-09`/`C-10` had sorting, observer-frame, or Milky Way exclusion ambiguities; `D-02` lacked numeric-day formatting guidance; split HTTP writes to `/dump` could crash `celestia-kai`.<br>**Fixes**: Clarified instructions/reference frames on 5 tasks, corrected `C-09`/`D-02` answers/evaluators, and switched `/dump` to atomic single-write socket requests. |
| **ChimeraX** | Biochemistry | 28 | **Issues**: `D-03` mislabeled an amino-acid sequence as a nucleic-acid sequence for AlphaFold; `C-04` had an incorrect ground-truth answer (`12` instead of `0`); slow REST extension startup caused initialization failures.<br>**Fixes**: Removed `D-03`, corrected `C-04` answer/evaluator to `0`, and added REST readiness retries. |
| **GRASS GIS** | Geoinformatics | 34 | **Issues**: 9 tasks (`B-03`–`B-10`, `B-12`) had narrow evaluator checks; `D-01` required `CHARACTER` while GRASS + SQLite reports `TEXT`; initial mouse placement obstructed the Console, and mapset switches hit transient HTTP 500 races.<br>**Fixes**: Updated 10 evaluators for real-environment and GUI/Console compatibility, added mapset-switch retries, and centered the mouse pointer on init. |
| **KAlgebra** | Symbolic Math | 31 | **Issues**: `A-03` positive samples all had `z > 0` (accepting only the upper branch); `C-07` evaluated `ln(x^2+1)` instead of `ln(x+1)`; `C-12` positive points did not lie on the target implicit curve and lacked coordinate-space metadata; `C-14` used diameter `2√2` as radius.<br>**Fixes**: Added symmetric ±`z` samples to `A-03`, recomputed `C-07`/`C-12`/`C-14` ground truth/points, added `"point_space": "cartesian"` for `C-12`, and bundled coordinate conversion, transport error handling, and init plot-count verification. |
| **Lean 4** | Theorem Proving | 26 | **Issues**: Several theorem statements had mathematical gaps or missing hypotheses (e.g., `A-02` strict `<` fails at `y=0`, `C-05` set inclusion does not imply compactness, `D-02` lacked convexity, `D-07` duplicated variable binding and missed integrability), `B-07` was defective, step budgets were tight, `LEAN_VM_USAGE` in `sci/Prompts.py` mistakenly contained TeXstudio text, and GNOME keyring modals blocked VS Code input.<br>**Fixes**: Replaced `B-07` with corrected `E-03` (`v₁ ≠ v₂`, `2e ≥ 3n`), fixed 15 task statements/budgets, fixed `LEAN_VM_USAGE`, and added VM reset and automatic GNOME keyring unlock. |
| **TeXstudio** | Scientific Writing | 16 | **Issues**: LaTeX compilation was broken in the original VM image; multiple tasks omitted explicit save/compile requirements (`C-04`/`C-05` also had typos); `B-04` enforced case-sensitive BibTeX title matching.<br>**Fixes**: Provided the `sci_bench_miktex_ready` snapshot with working LaTeX compilation, updated initialization and instructions across all 16 tasks, and made `B-04` title matching case-insensitive. |
| **Total** | **6 Domains** | **168** | **All 168 VM tasks verified against the companion Hugging Face VM image** |

### Directory Layout

```text
ScienceBoard-Verified/
├── main.py             # Standard evaluation entrypoint (VM tasks)
├── requirements.txt    # Python dependencies
├── sci/                # Benchmark framework & verified app evaluators
├── tasks/VM/           # 168 verified VM task definitions (JSON)
└── vm_config/          # VM setup reference
```

### Running ScienceBoard-Verified

1. Download `VM.zip` from Hugging Face ([lidaiqiang/ScienceBoard_Verified_Env](https://huggingface.co/lidaiqiang/ScienceBoard_Verified_Env), requires VMware Workstation Pro). It includes both required snapshots: `sci_bench` (Celestia, ChimeraX, GRASS GIS, KAlgebra) and `sci_bench_miktex_ready` (TeXstudio).
2. Install dependencies:
   ```bash
   cd ScienceBoard-Verified
   conda create -n sci python=3.11
   conda activate sci
   pip install -r requirements.txt
   ```
3. Set `VM_PATH` (pointing to the extracted `.vmx` or `VM.zip`) and your model API environment variables (e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`), then run `main.py` following the [official ScienceBoard usage guide](https://github.com/OS-Copilot/ScienceBoard).

## 🙏 Acknowledgments

The Resource-to-Skill pipeline of ScienceCUA is built on **DeepSeek Harness SDK
and its native runtime**. We thank the DeepSeek Harness team for providing the
infrastructure for agent execution, session management, and tool calling.

We thank **FastAPI, PyMuPDF, pypdf, Beautiful Soup**, and other open-source
projects and their contributors for supporting the web services and PDF/HTML
source processing in this project.

We also thank the developers and documentation authors of scientific software.
Their manuals, tutorials, and technical documentation provide the knowledge
foundation for constructing Skills and References from source resources.
