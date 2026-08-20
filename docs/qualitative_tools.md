# Qualitative Inspection Tools

*[中文版 / Chinese version: qualitative_tools_zh.md](qualitative_tools_zh.md)*

This repository ships a set of small tools for **looking at motion** rather than scoring it.
None of them train or evaluate anything: they take results that already exist on disk (ground
truth or generated `.npz`) and turn them into something you can watch, compare, or put in a
figure.

They live next to the code that produced them rather than in one directory. This page is the
index; each entry states what it consumes, what it produces, and how to launch it. Paths are
relative to the repository root.

Two practical notes before you start:

- Tools marked **interactive** start a local web server and open a page in your browser. They
  are meant for a human to look at results, so they have no batch mode.
- Tools that render SMPL meshes need the SMPL body model, which is **not** redistributed here —
  see the license note in [`../motionlab/rfmotion/PROVENANCE.md`](../motionlab/rfmotion/PROVENANCE.md).

> **Start here for anything non-interactive.** The batch tools now have unified entry points
> under [`../tools/`](../tools/README.md), which share one command-line contract: kebab-case
> flags, `--bank NAME=PATH`, a single `--out-dir`, `--dry-run`, `--json` for exactly one JSON
> object on stdout, and documented exit codes. [`../tools/TOOLS.json`](../tools/TOOLS.json) is the
> machine-readable index. The original scripts listed below still work and have not been moved or
> deleted, but the `tools/` entry point is the one to reach for.

> **And start here for most interactive use.** [`../tools/view_motion.py`](../tools/view_motion.py)
> is one entry point for what four of the pages below do separately: it opens any number of banks on
> one stage with a visibility checkbox each, plays the selected sample back as a skeleton or an
> SMPL-X mesh, carries over the shot composer, and switches to EXP4 edit pairs with `--pairs-json`.
> Against `motionlab/viz_npz.py`, `serve_smpl_mesh_viewer.py` and `viz_edit_results.py` its output
> is byte-identical, so it is a drop-in replacement for those three.
>
> It does **not** replace `serve_rotroot135_compare.py`, which additionally derives banks at run time
> with the root predictor, reads run-indexed result directories, and synthesises ground truth from
> raw motion plus the event cache. Note also that both `serve_rotroot135_compare.py` and
> `serve_qualitative_npz_picker.py` place the pelvis a constant `(0.003, -0.351, 0.012)` m away from
> where `view_motion.py` places it — see the `--joint-backend` note in
> [`../tools/README.md`](../tools/README.md). Every original below is kept, and keeping them is what
> makes those comparisons repeatable.

## Browsing generated motion

| Tool | Consumes | Produces |
|---|---|---|
| [`motionlab/viz_npz.py`](../motionlab/viz_npz.py) | any rotroot135 `.npz` (+ optional text `.jsonl`) | interactive skeleton player on `localhost:8765` |
| [`common/event_processing/trainfile/tools/serve_chain_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_chain_npz_viewer.py) | chain output (`{motionID}::txt00` → `[T,135]`, plus `::text`) | interactive skeleton player on `localhost:8797` |
| [`common/event_processing/trainfile/tools/serve_rotroot135_compare.py`](../common/event_processing/trainfile/tools/serve_rotroot135_compare.py) | ground truth + **several** rotroot135 banks at once | side-by-side comparison page, one checkbox per bank |
| [`common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py`](../common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py) | a rotroot135 bank + the event cache | a page for hand-picking which samples to show in a figure |

All four are interactive. For the first, third and fourth,
[`../tools/view_motion.py`](../tools/view_motion.py) is now the entry point to reach for — with the
caveats in the callout above for `serve_rotroot135_compare.py`. `serve_chain_npz_viewer.py` reads a
key format of its own and has no replacement.

## Inspecting the editing experiment (EXP4)

| Tool | Consumes | Produces |
|---|---|---|
| [`motionlab/viz_edit_results.py`](../motionlab/viz_edit_results.py) | `--pairs-json` + ground-truth motion dir + one or more generated dirs (`--ec-dir`/`--fs-dir`) | interactive page on `localhost:8766`; splices the ground-truth context around each generated B segment so you see the edit in place |
| [`common/exp_eval/viz_edit_pairs_review.py`](../common/exp_eval/viz_edit_pairs_review.py) | `--pairs-json` + ground-truth motion dir only | interactive page on `localhost:8767` for reviewing the edit pairs themselves, before any model is run |

The two differ only in whether generated results are loaded.

## Rendering SMPL meshes

| Tool | Consumes | Produces | Interactive |
|---|---|---|---|
| [`common/event_processing/trainfile/tools/serve_smpl_mesh_viewer.py`](../common/event_processing/trainfile/tools/serve_smpl_mesh_viewer.py) | rotroot135 `.npz` + SMPL model | browser mesh viewer; frames are saved from the page itself, and the saved filename records the frame range | yes |
| [`../tools/render_motion.py`](../tools/render_motion.py) | one or more `--bank NAME=PATH` rotroot135 banks + SMPL model | mp4 per sample, and optionally PNG keyframes, a vertex `.npz`, or a composite timelapse still | no |
| [`common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py`](../common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py) | rotroot135 `.npz` + `--key` + SMPL model | mp4, or PNG keyframes (`--save-keyframes`), skeleton overlay, or a vertex `.npz` | no |

`tools/render_motion.py` is the batch renderer to use; it also has `--backend skeleton`, which
renders the matplotlib skeleton animation and needs no SMPL body model. Its
`--export-timelapse` produces, as a command, the composite still that the viewer above otherwise
only produces when a human clicks its compose button — same composition rule and same filename
convention, though not pixel-identical shading.

`render_smpl_mesh_sequence.py` is the original single-file implementation, kept in place because
`serve_smpl_mesh_viewer.py` imports from it. Both need `pyrender`, `trimesh`, and `smplx`.

## Building shareable comparison bundles

| Tool | Consumes | Produces |
|---|---|---|
| [`../tools/build_mesh_bundle.py`](../tools/build_mesh_bundle.py) | two or more rotroot135 banks + a key list + the event cache | `--emit served`: a bundle directory with `manifest.json`, `assets/`, `index.html` and a small local server script. `--emit static`: one standalone HTML file with every asset inlined, so it can be emailed or attached. `--emit both`: both |

This is what the paper's EXP1 qualitative comparison is built from. Its default `--out-dir` and
its `manifest.json` schema are a published figure contract and must not be changed casually — the
generator that turns the manifest into the paper panel lives outside this repository.

The two original scripts, `export_exp1_mesh_compare_bundle.py` and
`make_static_mesh_demo_bundle.py`, remain in
`common/event_processing/trainfile/tools/` and still work.

## Composing and re-rendering saved clips

These operate purely on results that are already on disk — none of them run a model.

[`../tools/compose_saved_clips.py`](../tools/compose_saved_clips.py) is the entry point, with one
subcommand per operation:

| Subcommand | What it does | Original script |
|---|---|---|
| `concat` | concatenates two saved clips into a chain, aligning root translation and smoothing the seam over 12 frames | [`motionlab/chain_concat_raise_sit.py`](../motionlab/chain_concat_raise_sit.py) |
| `blend-parallel` | body-part blend of two saved clips into one parallel motion (overwrites the two hand channels) | [`motionlab/blend_raise_sit_parallel.py`](../motionlab/blend_raise_sit_parallel.py) |
| `blend-timed` | same, but the upper-body channel is only overwritten during a chosen frame window | [`motionlab/blend_raise_sit_timed.py`](../motionlab/blend_raise_sit_timed.py) |
| `rerender` | re-renders saved `.npz` clips to video without regenerating them (CPU only) | [`motionlab/rerender_from_saved_rotroot135.py`](../motionlab/rerender_from_saved_rotroot135.py) |
| `regen-verify` | regenerates a saved winning seed and checks it reproduces the stored result | [`motionlab/rerender_custom_single_event_best.py`](../motionlab/rerender_custom_single_event_best.py) |

`regen-verify` is the one subcommand that loads a generator; `blend-parallel` and `blend-timed`
load only the judge, which `--no-eval` skips.

These are how the paper's framework figure material was assembled; they are useful as worked
examples of chaining and body-part blending outside the full pipeline. Which clips they use and
every fixed constant — the 12-frame seam, the overlay window, the body parts each clip owns — come
from [`../tools/figures/framework_figure_spec.json`](../tools/figures/framework_figure_spec.json),
so reproducing the published figure and composing your own clips take the same code path. The
original scripts remain in `motionlab/` and still work.

## Tools that do run a model

| Tool | What it does | Original script |
|---|---|---|
| [`../tools/figures/gen_single_event_clips.py`](../tools/figures/gen_single_event_clips.py) | generates a fixed set of single-event demos with the Event Baseline, scores the candidates with the judge, and keeps the best seed per instance | [`motionlab/gen_custom_single_event_demo.py`](../motionlab/gen_custom_single_event_demo.py) |
| [`../tools/compose_saved_clips.py regen-verify`](../tools/compose_saved_clips.py) | regenerates a saved winning seed and checks it reproduces the stored result | [`motionlab/rerender_custom_single_event_best.py`](../motionlab/rerender_custom_single_event_best.py) |
| [`../tools/figures/vis_semantic_merged_events.py`](../tools/figures/vis_semantic_merged_events.py) | renders ground truth and generation side by side for a fixed set of event specifications | [`motionlab/vis_semantic_merged_events.py`](../motionlab/vis_semantic_merged_events.py) |

These require the Event Baseline checkpoint (see [`../CHECKPOINTS.md`](../CHECKPOINTS.md)); the
composition subcommands above consume their output. None of the `tools/` entry points duplicate
model code — the generation, scoring and reconstruction all come from the corresponding module
under `motionlab/`, which remains the single implementation and is still runnable directly.

## Viewing the judge's own representation

[`common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py)
reads the judge's `motion12` format rather than rotroot135, which makes it the only viewer for
that representation. Pass the bank to view with `--results_npz`.
