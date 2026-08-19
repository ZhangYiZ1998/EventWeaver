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

## Browsing generated motion

| Tool | Consumes | Produces |
|---|---|---|
| [`motionlab/viz_npz.py`](../motionlab/viz_npz.py) | any rotroot135 `.npz` (+ optional text `.jsonl`) | interactive skeleton player on `localhost:8765` |
| [`common/event_processing/trainfile/tools/serve_chain_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_chain_npz_viewer.py) | chain output (`{motionID}::txt00` → `[T,135]`, plus `::text`) | interactive skeleton player on `localhost:8797` |
| [`common/event_processing/trainfile/tools/serve_rotroot135_compare.py`](../common/event_processing/trainfile/tools/serve_rotroot135_compare.py) | ground truth + **several** rotroot135 banks at once | side-by-side comparison page, one checkbox per bank |
| [`common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py`](../common/event_processing/trainfile/tools/serve_qualitative_npz_picker.py) | a rotroot135 bank + the event cache | a page for hand-picking which samples to show in a figure |

All four are interactive. `viz_npz.py` is the one to reach for if you just want to see what is
inside an `.npz`.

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
| [`common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py`](../common/event_processing/trainfile/tools/render_smpl_mesh_sequence.py) | rotroot135 `.npz` + `--key` + SMPL model | mp4, or PNG keyframes (`--save-keyframes`), skeleton overlay, or a vertex `.npz` | no |

`render_smpl_mesh_sequence.py` is the batch counterpart and needs `pyrender`, `trimesh`, and
`smplx`.

## Building shareable comparison bundles

| Tool | Consumes | Produces |
|---|---|---|
| [`common/event_processing/trainfile/tools/export_exp1_mesh_compare_bundle.py`](../common/event_processing/trainfile/tools/export_exp1_mesh_compare_bundle.py) | a rotroot135 bank + a key list + the event cache | a self-contained bundle directory: `manifest.json`, `assets/`, `index.html`, and a small local server script |
| [`common/event_processing/trainfile/tools/make_static_mesh_demo_bundle.py`](../common/event_processing/trainfile/tools/make_static_mesh_demo_bundle.py) | a bundle produced by the tool above | one standalone HTML file with every asset inlined, so it can be emailed or attached |

The bundle produced by the first tool is what the paper's EXP1 qualitative comparison is built
from.

## Composing and re-rendering saved clips

These operate purely on results that are already on disk — none of them run a model.

| Tool | What it does |
|---|---|
| [`motionlab/chain_concat_raise_sit.py`](../motionlab/chain_concat_raise_sit.py) | concatenates two saved clips into a chain, aligning root translation and smoothing the seam over 12 frames |
| [`motionlab/blend_raise_sit_parallel.py`](../motionlab/blend_raise_sit_parallel.py) | body-part blend of two saved clips into one parallel motion (overwrites the two hand channels) |
| [`motionlab/blend_raise_sit_timed.py`](../motionlab/blend_raise_sit_timed.py) | same, but the upper-body channel is only overwritten during a chosen frame window |
| [`motionlab/rerender_from_saved_rotroot135.py`](../motionlab/rerender_from_saved_rotroot135.py) | re-renders saved `.npz` clips to video without regenerating them (CPU only) |

The three composition scripts are how the paper's framework figure material was assembled; they
are useful as worked examples of chaining and body-part blending outside the full pipeline.

## Tools that do run a model

| Tool | What it does |
|---|---|
| [`motionlab/gen_custom_single_event_demo.py`](../motionlab/gen_custom_single_event_demo.py) | generates a fixed set of single-event demos with the Event Baseline, scores the candidates with the judge, and keeps the best seed per instance |
| [`motionlab/rerender_custom_single_event_best.py`](../motionlab/rerender_custom_single_event_best.py) | regenerates a saved winning seed and checks it reproduces the stored result before overwriting it |
| [`motionlab/vis_semantic_merged_events.py`](../motionlab/vis_semantic_merged_events.py) | renders ground truth and generation side by side for a fixed set of event specifications |

The first two require the Event Baseline checkpoint (see [`../CHECKPOINTS.md`](../CHECKPOINTS.md));
the composition scripts above consume their output.

## Viewing the judge's own representation

[`common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py`](../common/event_processing/trainfile/tools/serve_motion12_npz_viewer.py)
reads the judge's `motion12` format rather than rotroot135, which makes it the only viewer for
that representation. Pass the bank to view with `--results_npz`.
