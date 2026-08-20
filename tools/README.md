# tools/ — the qualitative toolkit

*[中文版 / Chinese version: README_zh.md](README_zh.md)*

Batch, non-interactive tools for **looking at motion** rather than scoring it.
They take results that already exist on disk — ground truth or generated `.npz` — and turn them
into something you can watch, compare, or put in a figure. None of them trains anything, and only
two of them load a generator at all.

Everything here follows one command-line contract, so a script or an agent can drive the whole set
without reading any source. The machine-readable index is [`TOOLS.json`](TOOLS.json).

The one **interactive** browser viewer lives here: [`view_motion.py`](view_motion.py). The older
single-purpose `serve_*` viewers it supersedes still sit next to the code that produced them and
remain indexed in [`../docs/qualitative_tools.md`](../docs/qualitative_tools.md); they are kept so
their output can be diffed against this one.

## Layout

```
tools/
├── README.md / README_zh.md      this page
├── TOOLS.json                    machine-readable manifest (generated)
├── build_tools_manifest.py       regenerates TOOLS.json
├── view_motion.py                the interactive viewer: many banks, skeleton or mesh, edit pairs
├── view_motion_bank.py           browse a single bank: skeleton playback per sample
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
    ├── viewer_data.py            multi-bank sample indexing behind the interactive viewer
    ├── edit_pairs.py             EXP4 edit-pair splicing and its ground-truth loading
    └── webapp/                   browser assets: view_motion.html and the bundle pages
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
| **`--dry-run`** | Reports the files it would write and writes none of them. It also **validates every model asset it resolved** — a missing checkpoint, judge, predictor or body model exits `3` with the same message the real run would give, while loading nothing and needing no GPU. Missing *data* inputs stay warnings on stderr: a clip that a later step has not generated yet is a normal state, not an error. |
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

### `view_motion.py`

The one interactive viewer. It opens any number of banks on a single stage, lists their samples in a
sidebar with the conditioning text that produced each one, and plays the selected sample back as a
skeleton or as an SMPL-X mesh. Nothing is written to disk.

It brings together what five separate pages used to do:

| It takes over from | What that page contributed |
|---|---|
| `view_motion_bank.py` | the sample sidebar — verb, frame count, conditioning text — and playback |
| `serve_smpl_mesh_viewer.py` | the SMPL-X mesh stage, colour picker, floor, and the shot composer |
| `serve_rotroot135_compare.py` | several banks on one stage, one visibility checkbox each |
| `serve_qualitative_npz_picker.py` | the cross-bank key intersection and event-cache metadata |
| `viz_edit_results.py` / `viz_edit_pairs_review.py` | EXP4 edit pairs, spliced back into their ground-truth context |

All five originals stay exactly where they are. This tool is additive; nothing was removed.

Two of them are only **partly** taken over, and the parts that are missing are deliberate rather
than overlooked:

* `serve_rotroot135_compare.py` also derives extra banks at run time by re-predicting root
  trajectory with the root predictor (`--rootpred_*`), reads run-indexed result directories
  (`--noroll_runs_dir`, `--rollout_runs_dir`, `--default_run`) with a run selector in the page, and
  synthesises ground truth from raw motion plus the event cache instead of a pre-exported bank.
  None of that is here — porting it would make this viewer load a checkpoint, which is the one
  property that lets it open a large bank instantly with no model. Use the original when you need
  those.
* `viz_edit_results.py` also draws a timeline strip marking where the edit sits, offers a
  *follow root* camera, highlights the replaced phrase inside the caption, and lays the methods out
  in a 2×2 grid. The spliced motion itself is byte-identical here; only that presentation is absent.

```bash
python tools/view_motion.py \
  --bank gt=docs/experiments/demo20_gt_blended_rotroot135.npz \
  --bank ec=motionlab/vis/molingo_wavecheck/event_exp3/mol_event_exp3_demo20_seed300_run00.npz \
  --bank fs=motionlab/vis/molingo_wavecheck/fullseq_exp3/mol_fs_exp3_demo20_seed300_run00.npz \
  --intersect --port 0 --json
```

**Several banks at once.** Each `--bank NAME=PATH` becomes one stage track with its own colour and
its own visibility checkbox. The sidebar marks, per sample, which banks hold that key; `--intersect`
(or the *shared keys only* checkbox) narrows the list to the keys every bank has, which is how you
pick a sample that all methods produced. The `Spread`, `Gap` and `Axis` controls space the visible
banks apart on the stage so they do not overlap.

**Skeleton or mesh.** Skeleton is the default and needs **no SMPL body model, no torch and no GPU**:
joints come from pure-NumPy forward kinematics over a fixed rest skeleton, and frame counts are read
from the NPZ member headers rather than by decompressing every sample, so a four-thousand-sample bank
opens immediately. Mesh runs real neutral SMPL-X forward kinematics and therefore needs
`--smpl-model`; it is computed lazily — only for the sample you selected, and only for the banks
whose checkbox is on. Without a body model the page still serves in full and the `Mesh` button
reports why it is unavailable instead of failing.

**Conditioning text** is resolved in a fixed order, first hit wins: a `<key>::text` entry inside the
bank, then `--text-map` (a JSONL side file), then `--event-cache` (`local_text`, then `caption`).
`--keys-file` restricts the sidebar to a written-down list of keys.

**Snapshots.** `Shot frame`, `Undo`, `Clear` and `Compose PNG` behave exactly as they did in
`serve_smpl_mesh_viewer.py`, down to the composition rule — shots ordered by frame, shot *i* of *n*
lightened towards white by `0.78*(1-t)`, drawn at opacity `0.56 + 0.40*t` and offset along the spread
axis — and the download filename, `<key>_timelapse_<frames>.png` with one-based frame numbers.
[`render_motion.py --export-timelapse`](render_motion.py) reproduces that same composition offline.
Composing works in skeleton mode too, so a bank opened without a body model can still export a
figure still.

**Edit mode.** `--pairs-json` switches the sidebar to EXP4 edit pairs. Each generated B segment is
rigidly spliced back between its untouched ground-truth context — the segment's first root position
and yaw are matched to the last frame of the prefix, and the suffix to the last frame of the segment,
with no blending at either seam — so the edit is seen in place rather than on its own.
`--motion-dir` supplies the ground truth; `--ec-dir`, `--fs-dir` and `--ctx-dir` each add one
generated track, with repeated runs in a directory averaged per key. With no generated directory it
degrades to reviewing the pairs themselves: the source motion and the donor motion side by side,
with the A and B event bounds reported.

```bash
python tools/view_motion.py \
  --pairs-json datasets/thesis/edit_workspace/edit_pairs_v5.json \
  --motion-dir datasets/HumanML3D/single_motionnew \
  --port 0 --json
```

`--port 0` picks any free port; the tool binds loopback by default, warns on any other `--host`, and
prints the matching `ssh -L` line for remote work.

#### `--joint-backend`

`approx` (default) is the model-free reconstruction that `view_motion_bank.py` and the edit viewers
have always used. `smpl_fk` runs real SMPL forward kinematics and needs `--smpl-model`. Both place
the pelvis at the stored root translation, so they agree up to genuine FK differences.
`serve_qualitative_npz_picker.py` and `serve_rotroot135_compare.py` instead leave the SMPL pelvis
rest offset in, so their joints sit a constant `(0.003, -0.351, 0.012)` m away from these — invisible
in their own auto-fitted canvases, but it would misplace a figure relative to this page's floor. If a
figure's sample was chosen in one of those two pages, expect the body to sit that much lower here;
the pose itself is unaffected.

#### Why the originals are still here

Each capability was checked against the page it came from, on real repository data, same sample and
same input file:

* `view_motion_bank.py` — `/api/sample` skeleton joints are **byte-identical**.
* `serve_smpl_mesh_viewer.py` — `/vertices.bin`, `/joints.bin` and `/faces.bin` are
  **byte-identical**, as is the bounds metadata.
* `viz_edit_results.py` — over the full 97-pair set, with both generated directories loaded, the
  spliced joints, the rewritten caption and the per-track edit bounds are **byte-identical**.
* `viz_edit_pairs_review.py` — identical up to the five-decimal payload rounding this viewer applies
  to every JSON array (`max |diff| = 5.1e-6` m); rounding the original's float32 output the same way
  reproduces this one **exactly**, element for element.
* `serve_rotroot135_compare.py` and `serve_qualitative_npz_picker.py` — **not** byte-identical, by
  the constant pelvis offset described under `--joint-backend` above. Same pose, different floor
  height.

Keeping the originals is what makes those diffs repeatable.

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

## Running these tools with a different model

Nothing about which trained model these tools load is compiled in. Every model
asset is a value in `framework_figure_spec.json`, and every one of those values has a
command-line flag that overrides it, so pointing a tool at a model trained later needs no
code change.

| Asset | Flags | Used by | Key in the specification |
|---|---|---|---|
| Generator experiment directory | `--exp-dir` | `gen_single_event_clips`, `vis_semantic_merged_events`, `compose_saved_clips regen-verify` | `experiment_dir` / `semantic_merged_events.experiment_dir` |
| Generator checkpoint | `--checkpoint` | same | `checkpoint` / `semantic_merged_events.checkpoint` |
| Action/part judge | `--judge-config`, `--judge-checkpoint`, `--judge-asset-cwd` | `gen_single_event_clips`, `compose_saved_clips blend-parallel` / `blend-timed` | `judge.*` |
| Root predictor | `--root-predictor-config`, `--root-predictor-checkpoint`, `--root-predictor-mean`, `--root-predictor-std` | `gen_single_event_clips`, `compose_saved_clips regen-verify` | `root_predictor.*` |
| CUSTOM138 mean / std | `--mean`, `--std` | `vis_semantic_merged_events` | `semantic_merged_events.mean` / `.std` |
| SMPL-X body model | `--smpl-model` | every tool that renders | not in the specification: `gen_single_event_clips` and `compose_saved_clips` read it from the experiment config, `render_motion` and `build_mesh_bundle` default to `datasets/models/SMPLX_NEUTRAL.npz`, `vis_semantic_merged_events` searches the usual locations |

Every one of these defaults to the empty string and means "use the value in `--spec`",
so passing none of them reproduces the published behaviour exactly.

### Two ways to do it

**One or two assets: pass the flags.**

```bash
python tools/figures/gen_single_event_clips.py \
  --exp-dir  path/to/your_experiment \
  --checkpoint path/to/your_experiment/checkpoints/epoch=NNN.ckpt \
  --instances 02_raise_rhand --n-candidates 4 --json
```

**Several assets at once: copy the specification.** This is the cleaner route, because the
model set then lives in one reviewable file instead of a long command line, and the same
file drives every tool in this directory:

```bash
cp tools/figures/framework_figure_spec.json my_model_spec.json
# edit experiment_dir, checkpoint, judge.*, root_predictor.* ...
python tools/figures/gen_single_event_clips.py --spec my_model_spec.json --json
python tools/compose_saved_clips.py regen-verify --spec my_model_spec.json --json
```

A flag still wins over the copy, so the two can be mixed.

### Check the swap before paying for a run

`--dry-run --json` resolves every model path without loading anything, reports them under
`extra.models`, and **exits `3` if any of them is missing** — with the same
`MissingInputError` message the real run would produce. This is the cheap pass to run before
queueing a GPU job:

```bash
python tools/figures/gen_single_event_clips.py --dry-run --json \
  --checkpoint path/to/your.ckpt | python -m json.tool
```

```console
$ python tools/figures/gen_single_event_clips.py --dry-run --json --checkpoint no/such.ckpt
{"tool": "gen_single_event_clips", "status": "error", "error_type": "MissingInputError",
 "error": "generator checkpoint not found: no/such.ckpt", "exit_code": 3, "dry_run": true}
$ echo $?
3
```

Only assets the selected work actually loads are checked, so the set is per subcommand:
`concat` and `rerender` load no model at all, and `blend-parallel` / `blend-timed` under
`--no-eval` never open the judge — a missing judge checkpoint there is reported on stderr and
the run still succeeds.

### What will work, and what will not

**Supported: another checkpoint trained by this repository's own rfmotion-family code.**
The architecture is not hard-coded anywhere in `tools/`. It is read at load time from the
`config_*_train.yaml` file inside the experiment directory: `cfg.model.model_type` selects a
module under `motionlab/rfmotion/models/modeltype/`, and the CUSTOM138 statistics come from
the datamodule that same config builds. Two consequences:

* **`--exp-dir` and `--checkpoint` belong together.** The config in the experiment directory
  defines the network that the checkpoint's weights are loaded into. Pointing `--checkpoint`
  at a model from a different run while leaving `--exp-dir` on the old one loads the wrong
  architecture.
* For `gen_single_event_clips` and `compose_saved_clips regen-verify` you do **not** pass
  CUSTOM138 mean/std: they follow `--exp-dir` automatically.

The generation routes additionally require the model to be a rectified-flow one. They call
`text_encoder`, `diffusion_reverse` and `decode_latent_into_motion` (and, for
`vis_semantic_merged_events`, `get_paired_motion_one` and `encode_motion_into_latent`), and
they check `condition_type` -- `text` for `gen_single_event_clips`, `source_text` for
`vis_semantic_merged_events` -- and refuse a VAE model.

**Not supported: a model from a different architecture family.** MARDM and MoLingo
checkpoints cannot be loaded through these flags. This is worth stating precisely, because
the failure is not where you would expect it: `motionlab/rfmotion/models/modeltype/mardm.py`
exists, so a config with `model_type: mardm` is *constructible* by the same factory. But that
class exposes `generate_motion` and implements none of `diffusion_reverse`,
`encode_motion_into_latent` or `decode_latent_into_motion`, so the tools fail with an
`AttributeError` rather than a clean message. Those families have their own entry points
under `mardm/` and `molingo/`; these flags do not bridge them.

**A mismatched checkpoint can load quietly.** `vis_semantic_merged_events` restores weights
with `strict=False` and prints `[load_model] missing=N, unexpected=M` to stderr. Non-zero
counts mean part of the network kept its random initialization and the output is not
meaningful. Read those two numbers before trusting a video.

**Swapping the judge means swapping three values.** The judge opens
`HumanML3D/action_dic.pkl` and its normalization statistics by cwd-relative name, which is
what `--judge-asset-cwd` exists for; a judge whose assets live elsewhere needs all three
flags. Its verb-head set must also cover the verbs being scored.

**`--smpl-model` is not a generator.** It selects the SMPL-X body model used for forward
kinematics and rendering, and is independent of which motion model produced the rotations.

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
