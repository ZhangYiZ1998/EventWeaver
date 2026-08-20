#!/usr/bin/env python3
"""Build the EXP1 side-by-side SMPL-X mesh comparison bundle.

This is the source of the paper's EXP1 qualitative comparison. It converts
matching rotroot135 samples from two motion banks into browser-ready typed
buffers plus a local comparison page, and can additionally emit a
self-contained variant whose assets are inlined as base64 so the page opens by
double-click with no server.

Contract, do not change casually
    The default ``--out-dir`` and the ``manifest.json`` schema are a published
    figure contract. The downstream panel generator that turns this manifest
    into the paper figure lives outside this repository, so a schema change
    cannot be validated here and would silently make a published figure
    unreproducible.

Inputs
    ``--bank NAME=PATH`` NPZ banks whose entries are float32 ``[T,135]``, a key
    list, an event-cache JSON for display metadata, and an SMPL-X model NPZ.

Outputs
    Served bundle: ``manifest.json``, ``selected_keys.txt``, ``index.html``,
    ``start_local_server.py``, ``vendor/``, ``assets/faces.bin`` (uint32) and
    per-key/bank float32 ``vertices.bin``/``joints.bin`` with a ``meta.json``.
    Static bundle: ``index.html``, ``README.md``, ``vendor/three.min.js`` and
    one ``assets_js/<slug>.js`` base64 chunk per sample.
    Both also get a ``run_meta.json``.

Example
    python tools/build_mesh_bundle.py --emit both --dry-run --json

Determinism: no model is sampled and no random numbers are drawn, so there is
no ``--seed``; the same inputs always produce the same bundle.
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from toolkit import bank_io, cli, paths, render_backends, webapp  # noqa: E402

TOOL = "build_mesh_bundle"
ENTRY = "tools/build_mesh_bundle.py"

TOOL_MANIFEST = {
    "summary": "Builds the EXP1 side-by-side mesh comparison bundle, and optionally its self-contained static variant.",
    "when_to_use": (
        "Use this to rebuild the source of the paper's EXP1 qualitative comparison, or to build the "
        "same kind of two-bank mesh comparison for a different pair of models. Use --emit static to "
        "turn an existing bundle into one HTML file that opens by double-click and can be attached "
        "to an email."
    ),
    "requires_model": False,
    "interactive": False,
    "inputs": (
        "Two or more NPZ banks whose entries are float32 [T,135] rotroot135 and contain every selected "
        "key, a key list (--keys / --keys-file, defaulting to the ten published EXP1 keys), an event "
        "cache JSON for display metadata (auto-discovered), an SMPL-X model NPZ, and the vendored "
        "browser dependencies, which are located automatically in an existing bundle when the original "
        "web_vendor directory is absent."
    ),
    "outputs": (
        "Served bundle under --out-dir: manifest.json (schema is a published figure contract), "
        "selected_keys.txt, index.html, start_local_server.py, vendor/, assets/faces.bin as uint32, and "
        "per key and bank float32 vertices.bin / joints.bin with meta.json. Static bundle under "
        "--static-out-dir: index.html, README.md, vendor/three.min.js and assets_js/<slug>.js. Both get "
        "a run_meta.json carrying created_by, argv, git_rev and timestamp."
    ),
    "example": "python tools/build_mesh_bundle.py --emit both --json",
}

# The ten samples selected by hand for the EXP1 panel.
DEFAULT_KEYS = [
    "balance|002625|0|299",
    "balance|000273|186|242",
    "walk|000014|0|299",
    "stretch|000096|33|175",
    "punch|002746|67|111",
    "point|003955|25|66",
    "kick|000017|30|71",
    "dance|005199|33|299",
    "throw|000925|47|71",
    "drink|011317|100|249",
]

# The viewer page addresses these two bank names directly, so a custom
# comparison should keep them unless the page is changed too.
DEFAULT_BANK_SPECS = [
    "event_baseline:EventBaseline="
    "motionlab/experiments/rfmotion_seperate/custom138_text_baseline_2gpu"
    "/exports/mb_s1/run_01/results_rotroot135.npz",
    "fullseq:FullSeq="
    "motionlab/experiments/rfmotion_seperate/debug--custom138_text_fullseq_randsample_2gpu"
    "/exports/fs_on_events/run_01/results_rotroot135.npz",
]

MANIFEST_TITLE = "EXP1 selected mesh comparison"
STATIC_MANIFEST_TITLE = "EXP1 mesh demo"
VENDOR_FILES = ("three.module.js", "OrbitControls.js")
STATIC_VENDOR_FILE = "three.min.js"


def build_parser() -> cli.ToolArgumentParser:
    """Define the command-line interface."""
    parser = cli.new_parser(
        prog=ENTRY,
        description="Build the EXP1 mesh comparison bundle, its static variant, or both.",
    )
    cli.add_out_dir_arg(
        parser,
        default=paths.EXP1_BUNDLE_REL,
        help_text=(
            "Served bundle directory. The default is the published EXP1 figure contract path "
            "and should only be changed for an unrelated comparison."
        ),
    )
    parser.add_argument(
        "--static-out-dir",
        default=paths.EXP1_STATIC_BUNDLE_REL,
        help="Directory for the direct-open static bundle.",
    )
    parser.add_argument(
        "--emit",
        default="served",
        choices=["served", "static", "both"],
        help="served exports the bundle; static rebuilds the inlined page from an existing bundle.",
    )
    cli.add_bank_arg(
        parser,
        help_text=(
            "Comparison bank as NAME=PATH or NAME:LABEL=PATH; the legacy NAME,LABEL,PATH form is "
            "also accepted. Repeatable. Defaults to the two EXP1 banks."
        ),
    )
    cli.add_key_args(parser)
    parser.add_argument("--event-cache", default="", help="Event cache JSON. Auto-discovered when omitted.")
    parser.add_argument("--smpl-model", default=paths.SMPL_MODEL_REL, help="Neutral SMPL-X model NPZ.")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda:0")
    parser.add_argument("--batch-size", type=int, default=96, help="SMPL-X forward batch size.")
    parser.add_argument("--frame-stride", type=int, default=1, help="Keep every N-th frame.")
    parser.add_argument("--max-frames", type=int, default=0, help="Cap after striding; 0 keeps all frames.")
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before writing.")
    return cli.add_machine_args(parser)


def _compact_event_meta(key: str, event_items: dict[str, Any]) -> dict[str, Any]:
    """Build one manifest item from a sample key and the event cache.

    The key layout is ``verb|motion-id|start|end``. Missing cache entries leave
    the display fields blank rather than failing the export.
    """
    item = event_items.get(key, {}) if isinstance(event_items, dict) else {}
    fields = key.split("|")
    out: dict[str, Any] = {
        "key": key,
        "slug": render_backends.slug(key),
        "verb": fields[0] if len(fields) > 0 else "",
        "name": fields[1] if len(fields) > 1 else "",
        "start": int(fields[2]) if len(fields) > 2 and fields[2].isdigit() else None,
        "end": int(fields[3]) if len(fields) > 3 and fields[3].isdigit() else None,
        "local_text": "",
        "caption": "",
        "parts_hint": [],
    }
    if isinstance(item, dict):
        ev = item.get("event") if isinstance(item.get("event"), dict) else {}
        for src, dst in [
            ("local_text", "local_text"),
            ("text", "local_text"),
            ("caption", "caption"),
            ("caption_en", "caption"),
            ("local_text_en", "local_text"),
        ]:
            if not out.get(dst) and item.get(src):
                out[dst] = str(item.get(src))
        if not out["local_text"] and ev.get("local_text"):
            out["local_text"] = str(ev.get("local_text"))
        if not out["verb"] and ev.get("trigger_lemma"):
            out["verb"] = str(ev.get("trigger_lemma"))
        parts = (
            item.get("parts_hint")
            or item.get("part_targets")
            or item.get("parts")
            or ev.get("parts_hint")
            or []
        )
        if isinstance(parts, (list, tuple)):
            out["parts_hint"] = [str(x) for x in parts]
    return out


def _write_bytes(path: Path, arr: np.ndarray) -> Path:
    """Write an array as contiguous headerless C-order bytes.

    The caller fixes the dtype: vertices and joints are float32 coordinate
    triples in metres, flattened faces are uint32 triangle indices.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(arr).tobytes(order="C"))
    return path


def _install_vendor(out_dir: Path, names: tuple[str, ...], result: cli.RunResult) -> None:
    """Copy the vendored browser dependencies into a bundle."""
    for name in names:
        src = paths.find_vendor_file(name)
        if src is None:
            raise cli.MissingInputError(
                f"vendored browser dependency not found: {name}. "
                "It is not redistributed in this repository; copy it from an existing bundle's vendor/ directory."
            )
        dst = out_dir / "vendor" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        result.add_output(dst, "vendor")


def _export_served(args, result: cli.RunResult, out_dir: Path) -> Path:
    """Export the served bundle and return its manifest path."""
    keys = bank_io.read_keys(args.keys, args.keys_file, DEFAULT_KEYS)
    banks = bank_io.parse_bank_specs(args.bank, [bank_io.parse_bank_spec(s) for s in DEFAULT_BANK_SPECS])
    smpl_model = paths.resolve_under_repo(args.smpl_model)

    if args.event_cache:
        event_cache = paths.resolve_under_repo(args.event_cache)
    else:
        event_cache = paths.find_event_cache("test")

    result.count("keys", len(keys))
    result.count("banks", len(banks))

    manifest_path = out_dir / "manifest.json"
    assets_dir = out_dir / "assets"

    if args.dry_run:
        for spec in banks:
            if not spec.path.is_file():
                cli.log(f"[{TOOL}] bank would be missing at run time: {paths.rel_to_repo(spec.path)}")
        if not smpl_model.exists():
            cli.log(f"[{TOOL}] SMPL-X model would be missing at run time: {paths.rel_to_repo(smpl_model)}")
        if paths.find_vendor_file(VENDOR_FILES[0]) is None:
            cli.log(f"[{TOOL}] vendored browser dependencies would be missing at run time")
        result.add_output(manifest_path, "manifest", written=False)
        result.add_output(out_dir / "selected_keys.txt", "keys", written=False)
        result.add_output(out_dir / "index.html", "page", written=False)
        result.add_output(out_dir / "start_local_server.py", "server", written=False)
        result.add_output(assets_dir / "faces.bin", "faces", written=False)
        for key in keys:
            item_slug = render_backends.slug(key)
            for spec in banks:
                result.add_output(assets_dir / item_slug / spec.name / "vertices.bin", "vertices", written=False)
                result.add_output(assets_dir / item_slug / spec.name / "joints.bin", "joints", written=False)
                result.add_output(assets_dir / item_slug / spec.name / "meta.json", "meta", written=False)
        return manifest_path

    import torch

    for spec in banks:
        cli.require_file(spec.path, f"bank {spec.name!r}")
    cli.require_file(smpl_model, "SMPL-X model")
    if paths.find_vendor_file(VENDOR_FILES[0]) is None:
        raise cli.MissingInputError(
            "vendored browser dependencies not found; the bundle page cannot be assembled"
        )

    if out_dir.exists() and args.clean:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    event_items = bank_io.load_event_items(event_cache)
    device = render_backends.resolve_device(args.device)

    manifest: dict[str, Any] = {
        "title": MANIFEST_TITLE,
        "created_by": ENTRY,
        "smpl_model": paths.rel_to_repo(smpl_model),
        "frame_stride": int(args.frame_stride),
        "banks": [spec.to_dict() for spec in banks],
        "items": [],
    }

    faces_written = False
    for idx, key in enumerate(keys, start=1):
        item = _compact_event_meta(key, event_items)
        item["models"] = {}
        item_slug = item["slug"]
        cli.log(f"[{TOOL}] [{idx}/{len(keys)}] {key}")
        for spec in banks:
            cli.log(f"[{TOOL}]   - {spec.label}: SMPL-X forward")
            data = render_backends.MeshViewerData(
                input_path=spec.path,
                key=key,
                smpl_model=smpl_model,
                device=device,
                frame_stride=int(args.frame_stride),
                max_frames=int(args.max_frames),
                batch_size=int(args.batch_size),
            )
            model_dir = assets_dir / item_slug / spec.name
            result.add_output(
                _write_bytes(model_dir / "vertices.bin", data.vertices.astype(np.float32)), "vertices"
            )
            result.add_output(
                _write_bytes(model_dir / "joints.bin", data.joints.astype(np.float32)), "joints"
            )
            meta = dict(data.meta)
            meta["input"] = paths.rel_to_repo(spec.path)
            meta.update(
                {
                    "bank": spec.name,
                    "bank_label": spec.label,
                    "vertices": f"assets/{item_slug}/{spec.name}/vertices.bin",
                    "joints": f"assets/{item_slug}/{spec.name}/joints.bin",
                }
            )
            (model_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            result.add_output(model_dir / "meta.json", "meta")
            item["models"][spec.name] = meta
            if not faces_written:
                result.add_output(
                    _write_bytes(assets_dir / "faces.bin", data.faces.astype(np.uint32).reshape(-1)),
                    "faces",
                )
                manifest["faces"] = {
                    "path": "assets/faces.bin",
                    "face_count": int(data.faces.shape[0]),
                    "dtype": "uint32",
                }
                faces_written = True
            del data
            if getattr(device, "type", "") == "cuda":
                torch.cuda.empty_cache()
        manifest["items"].append(item)

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result.add_output(manifest_path, "manifest")
    (out_dir / "selected_keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    result.add_output(out_dir / "selected_keys.txt", "keys")
    (out_dir / "index.html").write_text(webapp.read_asset("mesh_compare.html"), encoding="utf-8")
    result.add_output(out_dir / "index.html", "page")
    (out_dir / "start_local_server.py").write_text(
        webapp.read_asset("start_local_server.py"), encoding="utf-8"
    )
    result.add_output(out_dir / "start_local_server.py", "server")
    _install_vendor(out_dir, VENDOR_FILES, result)
    cli.log(f"[{TOOL}] open with: cd {paths.rel_to_repo(out_dir)} && python start_local_server.py")
    return manifest_path


def _b64(path: Path) -> str:
    """Read a binary asset and return its ASCII base64 encoding."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _export_static(args, result: cli.RunResult, src_dir: Path, out_dir: Path) -> None:
    """Rebuild the direct-open static bundle from a served bundle."""
    manifest_path = src_dir / "manifest.json"

    if args.dry_run:
        if not manifest_path.is_file():
            cli.log(f"[{TOOL}] source manifest would be missing at run time: {paths.rel_to_repo(manifest_path)}")
        result.add_output(out_dir / "index.html", "page", written=False)
        result.add_output(out_dir / "README.md", "readme", written=False)
        result.add_output(out_dir / "vendor" / STATIC_VENDOR_FILE, "vendor", written=False)
        result.add_output(out_dir / "assets_js", "asset_dir", written=False)
        return

    cli.require_file(manifest_path, "source bundle manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets_js").mkdir(parents=True, exist_ok=True)

    faces_b64 = _b64(src_dir / manifest["faces"]["path"])
    static_manifest: dict[str, Any] = {
        "title": manifest.get("title", STATIC_MANIFEST_TITLE),
        "banks": manifest.get("banks", []),
        "items": [],
    }
    slim_fields = ["key", "slug", "verb", "name", "start", "end", "local_text", "caption", "parts_hint"]
    meta_fields = ["frames", "vertex_count", "joint_count", "face_count", "bounds"]

    for item in manifest["items"]:
        slim = {k: item.get(k) for k in slim_fields}
        slim["models"] = {}
        chunks: dict[str, str] = {}
        for bank_key, meta in item["models"].items():
            slim["models"][bank_key] = {k: meta[k] for k in meta_fields if k in meta}
            chunks[bank_key] = _b64(src_dir / meta["vertices"])
        static_manifest["items"].append(slim)
        js = (
            "window.EXP1_MESH_CHUNKS=window.EXP1_MESH_CHUNKS||{};\n"
            f"window.EXP1_MESH_CHUNKS[{json.dumps(item['slug'], ensure_ascii=False)}]="
            + json.dumps(chunks, separators=(",", ":"))
            + ";\n"
        )
        chunk_path = out_dir / "assets_js" / f"{item['slug']}.js"
        chunk_path.write_text(js, encoding="utf-8")
        result.add_output(chunk_path, "asset_chunk")

    _install_vendor(out_dir, (STATIC_VENDOR_FILE,), result)

    html = webapp.read_asset("mesh_compare_static.html")
    html = html.replace("__MANIFEST__", json.dumps(static_manifest, ensure_ascii=False))
    html = html.replace("__FACES_B64__", faces_b64)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    result.add_output(out_dir / "index.html", "page")
    (out_dir / "README.md").write_text(webapp.read_asset("static_bundle_README.md"), encoding="utf-8")
    result.add_output(out_dir / "README.md", "readme")
    cli.log(f"[{TOOL}] open directly: {paths.rel_to_repo(out_dir / 'index.html')}")


def execute(args, result: cli.RunResult) -> None:
    """Emit the requested bundle variants."""
    out_dir = paths.resolve_under_repo(args.out_dir)
    static_dir = paths.resolve_under_repo(args.static_out_dir)
    result.set_out_dir(out_dir)
    result.extra["emit"] = args.emit
    result.extra["static_out_dir"] = paths.rel_to_repo(static_dir)

    if args.emit in ("served", "both"):
        _export_served(args, result, out_dir)
    if args.emit in ("static", "both"):
        _export_static(args, result, out_dir, static_dir)

    cli.write_run_meta(out_dir, result, ENTRY)


def main() -> int:
    """Entry point. Returns the process exit code."""
    paths.ensure_import_paths()
    return cli.run(TOOL, build_parser, execute)


if __name__ == "__main__":
    raise SystemExit(main())
