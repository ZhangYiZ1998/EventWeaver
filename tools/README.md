# tools/ — the qualitative toolkit

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

Batch, non-interactive tools for **looking at motion** rather than scoring it.
They take results that already exist on disk — ground truth or generated `.npz` — and turn them
into something you can watch, compare, or put in a figure. None of them trains anything, and only
two of them load a generator at all.

Everything here follows one command-line contract, so a script or an agent can drive the whole set
without reading any source. The machine-readable index is [`TOOLS.json`](TOOLS.json).

The **interactive** browser viewers are a separate family and are not part of this directory. They
still live next to the code that produced them and are indexed in
[`../docs/qualitative_tools.md`](../docs/qualitative_tools.md).

## Layout

```
tools/
├── README.md / README_zh.md      this page
├── TOOLS.json                    machine-readable manifest (generated)
├── build_tools_manifest.py       regenerates TOOLS.json
├── view_motion_bank.py           browse a bank in the browser: skeleton playback per sample
├── render_motion.py              render a bank to video, keyframes or a timelapse still
├── build_mesh_bundle.py          build the EXP1 mesh comparison bundle
├── compose_saved_clips.py        chain, blend and re-render stored clips
├── figures/
│   ├── framework_figure_spec.json  every fixed constant behind the framework figure
│   ├── gen_single_event_clips.py   generate and rank the single-event clips (needs a checkpoint)
│   └── vis_semantic_merged_events.py  ground truth vs generation videos (needs a checkpoint)
└── toolkit/                      shared library; import target only, no entry points
    ├── paths.py                  repository root and every default path
    ├── bank_io.py                bank loading, key selection, side files
    ├── convert.py                rotroot135 <-> joints, motion12 compatibility
    ├── render_backends.py        SMPL-X mesh and matplotlib skeleton renderers
    ├── compose.py                concatenation and body-part blending
    ├── figure_spec.py            reader for framework_figure_spec.json
    ├── cli.py                    the CLI contract below
    └── webapp/                   browser assets copied into generated bundles
```

## The command-line contract

Every tool in this directory obeys all of the following.

| Rule | Detail |
|---|---|
| **Flag style** | kebab-case throughout: `--out-dir`, never `--out_dir`. |
| **Input banks** | `--bank NAME=PATH`, repeatable. `NAME=` may be omitted for a single bank; `NAME:LABEL=PATH` sets a display label. |
| **Sample selection** | `--keys KEY` (repeatable) or `--keys-file PATH`, one key per line. |
| **Output root** | `--out-dir` is the only place artifacts are written. Defaults to `outputs/qualitative/<tool>/<run-id>/`. |
| **Relative paths** | Resolve against the repository root, not the working directory, so a command means the same thing from anywhere. |
| **`--dry-run`** | Reports the files it would write and writes none of them. Also warns about inputs that are missing but would be needed. |
| **`--json`** | stdout carries **exactly one** JSON object and nothing else; all logging goes to stderr. `json.loads(stdout)` never needs filtering — on success, on failure, and on a usage error alike. |
| **`run_meta.json`** | Every run that writes anything writes one next to its outputs: `created_by`, `argv`, `git_rev`, `timestamp`. |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | any other failure |
| `2` | usage error — a bad or missing flag, an unknown subcommand |
| `3` | a required input is missing or unreadable |

### The `--json` result object

```json
{
  "tool": "render_motion",
  "status": "ok",
  "dry_run": false,
  "out_dir": "outputs/qualitative/render_motion/20260101T000000Z",
  "outputs": [{"path": "...", "kind": "video", "written": true, "bytes": 21111}],
  "counts": {"banks": 1, "samples": 1, "rendered": 1},
  "elapsed_sec": 30.986,
  "exit_code": 0
}
```

On failure the object is `{"tool", "status": "error", "error_type", "error", "exit_code", "dry_run"}`.
Some tools add an `extra` object with tool-specific detail.

## The tools

### `view_motion_bank.py`

Serves a browser viewer for one bank. The sidebar lists every sample -- verb or name, frame count,
and conditioning text when the bank carries one -- and selecting a sample animates its 22-joint
skeleton in the main pane. This is the fastest way to see what a run produced; nothing is written
to disk and no SMPL body model is needed.

`--port 0` picks any free port, and the tool prints the matching `ssh -L` line for remote work.
With `--json` it emits the URL and sample count on stdout before serving, so a caller can find the
server it just started.

```bash
python tools/view_motion_bank.py \
  --bank motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/eval_npz/run_00.npz \
  --port 0 --json
```

Banks whose keys carry no `::text` entry can be captioned from a JSONL side file via `--text-map`.

### `render_motion.py`

Renders one or more banks. `--backend mesh` (default) runs neutral SMPL-X forward kinematics and
renders with pyrender; `--backend skeleton` renders this repository's matplotlib skeleton animation
and needs no SMPL body model.

```bash
python tools/render_motion.py \
  --bank raise=motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu/custom_single_event_demo/02_raise_rhand_BEST.npz \
  --out-dir outputs/qualitative/render_motion/raise --json
```

`--export-timelapse` writes the composite still that the interactive mesh viewer otherwise produces
only when a human clicks its "Compose PNG" button. It uses the page's own composition rule — shots
ordered by frame, each lightened towards white by `0.78·(1−t)`, drawn at opacity `0.56 + 0.40·t`,
and spread `0.42 m` apart along x — and the page's filename convention,
`<key>_timelapse_<one-based frames>.png`. It reproduces the **composition, not the shading**: this
renders with pyrender and the page renders with WebGL, so the two PNGs are not pixel-identical.

### `build_mesh_bundle.py`

Builds the EXP1 side-by-side mesh comparison. `--emit served` (default) writes the bundle plus a
tiny local server; `--emit static` turns an existing bundle into one HTML file that opens by
double-click; `--emit both` does both.

```bash
python tools/build_mesh_bundle.py --emit both --json
```

**The default `--out-dir` and the `manifest.json` schema are a published figure contract.** The
generator that turns that manifest into the paper panel lives outside this repository, so a schema
change cannot be validated here and would silently make a published figure unreproducible. Change
`--out-dir` only when you are building an unrelated comparison.

The bundle needs two vendored browser files. Their original `web_vendor/` source directory is not
part of the released tree, so the tool falls back to the `vendor/` directory of an existing bundle
and reports a clear exit-code-3 error when neither is available.

### `compose_saved_clips.py`

Operates on clips that already exist, with one positional subcommand:

| Subcommand | What it does | Needs a checkpoint |
|---|---|---|
| `concat` | tail-aligns two clips and concatenates them, smoothing the rotation jump over the seam | no |
| `blend-parallel` | body-part blend: one clip owns the lower body and root, another owns the hands | judge only, skip with `--no-eval` |
| `blend-timed` | same, but the overlay owns its channels only inside a frame window | judge only, skip with `--no-eval` |
| `rerender` | rebuilds joints through SMPL forward kinematics and re-renders the previews | no |
| `regen-verify` | regenerates a stored winner from its recorded seed and checks it reproduces | yes |

```bash
python tools/compose_saved_clips.py concat --out-dir outputs/qualitative/compose_saved_clips/chain --json
```

Every flag is global, so it may appear on either side of the subcommand. `rerender` and
`regen-verify` write copies into `--out-dir` by default and touch the source clips only with
`--in-place`.

### `figures/gen_single_event_clips.py` and `figures/vis_semantic_merged_events.py`

The two tools that load a generator. `gen_single_event_clips.py` produces the `*_BEST.npz` clips
that `compose_saved_clips.py` consumes; `vis_semantic_merged_events.py` renders ground truth against
generation for a fixed event list. Both need the checkpoints described in
[`../CHECKPOINTS.md`](../CHECKPOINTS.md).

Neither duplicates model code: the generation, scoring and reconstruction all come from the
corresponding module under `motionlab/`, which remains the single implementation.

## `framework_figure_spec.json`

The fixed constants behind the paper's framework figure — which clips to use, the four instance
prompts and durations, the 12-frame seam window, the `[0.6, 1.6)` second overlay interval, the body
parts each clip owns — used to be module-level constants that five separate scripts imported from a
sixth. They now live in one JSON file that is read at run time.

The practical consequence: reproducing the published figure and composing your own clips take
**exactly the same code path**. Copy the file, change the values, pass `--spec your_copy.json`.

## Dependencies

The mesh backend needs `pyrender`, `trimesh` and `smplx`, plus an SMPL-X body model that is **not**
redistributed here — see the licence note in
[`../motionlab/rfmotion/PROVENANCE.md`](../motionlab/rfmotion/PROVENANCE.md). These are imported
lazily, so `--help` and `--dry-run` work without them, and `--dry-run` reports which ones are
missing before you commit to a long job.

## Regenerating `TOOLS.json`

`TOOLS.json` is generated, never hand-edited. Every argument entry is read straight out of each
tool's own `argparse` definition, so the manifest cannot drift from the code:

```bash
python tools/build_tools_manifest.py            # rewrite it
python tools/build_tools_manifest.py --check    # exit 1 if it is out of date
```

The prose fields come from a `TOOL_MANIFEST` dictionary inside each tool module, next to the code
they describe. The output carries no timestamp, so regenerating without changing a tool produces a
byte-identical file.
