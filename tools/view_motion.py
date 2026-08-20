#!/usr/bin/env python3
"""Serve one browser viewer for every kind of motion this repository produces.

This is the single interactive stage of the qualitative toolkit. It opens any
number of motion banks side by side, lists their samples in a sidebar with the
conditioning text that produced each one, and plays the selected sample back as
a skeleton or as a SMPL-X mesh. With ``--pairs-json`` it switches to EXP4 edit
mode, where each sidebar entry is an edit pair and the generated B segment is
spliced back into its untouched ground-truth context.

Two representations, deliberately different in cost
---------------------------------------------------
*Skeleton* is reconstructed with pure NumPy forward kinematics over a fixed rest
skeleton. It needs no SMPL body model, no torch device and no GPU, which is why
a four-thousand-sample bank opens instantly and why this is the default.
*Mesh* runs real neutral SMPL-X forward kinematics, so it needs ``--smpl-model``
and it is computed lazily: only for the sample you selected, and only for the
banks whose checkbox is on. When the body model is absent the page still serves
and the mesh toggle reports why it is unavailable instead of failing.

Inputs
    ``--bank NAME=PATH`` NPZ banks of float32 ``[T,135]`` rotroot135 samples
    (22 local 6D rotations followed by a root translation in metres), repeatable.
    Conditioning text is read from ``<key>::text`` inside the bank, from a
    ``--text-map`` JSONL, or from an ``--event-cache`` JSON, in that order.
    Edit mode instead takes ``--pairs-json`` plus ``--motion-dir`` ground truth
    and zero or more directories of generated results.

Outputs
    Nothing is written to disk. HTML and JSON APIs are served on ``--host`` and
    ``--port`` until interrupted. With ``--json`` one object is printed to
    stdout first, carrying the URL, the bound port and the sample counts, so a
    caller can find the server it just started. All logging goes to stderr.

Example
    python tools/view_motion.py \\
        --bank gt=docs/experiments/demo20_gt_blended_rotroot135.npz \\
        --bank ec=motionlab/vis/molingo_wavecheck/event_exp3/mol_event_exp3_demo20_seed300_run00.npz \\
        --intersect --port 0 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

# ``tools/`` must be importable so ``toolkit`` resolves. The repository root is
# never computed here; toolkit.paths owns that.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from toolkit import bank_io, cli, paths  # noqa: E402
from toolkit.viewer_data import UnknownTrack  # noqa: E402
from toolkit.webapp import read_asset  # noqa: E402

TOOL = "view_motion"
ENTRY = "tools/view_motion.py"

TOOL_MANIFEST = {
    "summary": "Serves the one interactive viewer: many banks side by side, skeleton or SMPL-X mesh, plus EXP4 edit mode.",
    "when_to_use": (
        "Reach for this whenever the question is 'what does this actually look like'. It replaces "
        "five separate browser viewers: sample-by-sample browsing of one bank, several banks "
        "compared on one stage with a checkbox each, hand-picking figure samples from the keys "
        "several banks share, the SMPL-X mesh stage with its shot composer, and the EXP4 edit "
        "pairs. Use render_motion instead when you want files rather than a look."
    ),
    "requires_model": False,
    "interactive": True,
    "inputs": (
        "Repeatable --bank NAME=PATH NPZ banks of float32 [T,135] rotroot135 samples; optional "
        "--text-map JSONL and --event-cache JSON for the sidebar text; optional --keys-file to "
        "restrict the sidebar. Mesh mode additionally needs --smpl-model, which is not "
        "redistributed with this repository. Edit mode takes --pairs-json plus --motion-dir "
        "ground truth and any of --fs-dir/--ec-dir/--ctx-dir generated results."
    ),
    "outputs": (
        "Nothing is written to disk. HTML plus JSON APIs are served until interrupted; snapshot "
        "PNGs are composed and downloaded inside the browser. With --json one object carrying "
        "url, port, mode, tracks and sample counts is printed to stdout before serving."
    ),
    "example": (
        "python tools/view_motion.py --bank gt=docs/experiments/demo20_gt_blended_rotroot135.npz "
        "--bank ec=motionlab/vis/molingo_wavecheck/event_exp3/mol_event_exp3_demo20_seed300_run00.npz "
        "--intersect --port 0 --json"
    ),
}

# How many (track, key) mesh results to keep. Each is tens of megabytes of
# vertices, so the cache is small on purpose; recomputing one costs a second.
MESH_CACHE_SIZE = 6


class MeshUnavailable(cli.ToolError):
    """Mesh mode cannot run, but skeleton mode still can."""

    exit_code = cli.EXIT_MISSING_INPUT


class ViewerService:
    """Everything one served page needs: tracks, sidebar rows and mesh buffers.

    The two track sources -- :class:`toolkit.viewer_data.BankTracks` and
    :class:`toolkit.edit_pairs.EditPairTracks` -- expose the same small
    interface, so this class and the page below do not know which mode they are
    in beyond what they report in ``/api/info``.
    """

    def __init__(
        self,
        tracks: Any,
        smpl_model: Path | None,
        device_name: str,
        batch_size: int,
        frame_stride: int,
        max_frames: int,
        keys_filter: list[str] | None = None,
        intersect_default: bool = False,
    ) -> None:
        self.tracks = tracks
        self.smpl_model = smpl_model
        self.device_name = device_name
        self.batch_size = batch_size
        self.frame_stride = frame_stride
        self.max_frames = max_frames
        self.keys_filter = set(keys_filter or [])
        self.intersect_default = intersect_default
        self._mesh_cache: "OrderedDict[tuple[str, str], Any]" = OrderedDict()
        self._device: Any = None
        self.mesh_available, self.mesh_reason = self._probe_mesh()

    # -- capability probe --------------------------------------------------

    def _probe_mesh(self) -> tuple[bool, str]:
        """Decide up front whether the mesh toggle can work, and why not if it cannot."""
        import importlib.util

        if self.smpl_model is None or not Path(self.smpl_model).is_file():
            shown = paths.rel_to_repo(self.smpl_model) if self.smpl_model else paths.SMPL_MODEL_REL
            return False, (
                f"SMPL-X body model not found at {shown}. It is not redistributed with this "
                "repository; pass --smpl-model to enable mesh mode. Skeleton mode needs no model."
            )
        for module in ("torch", "smplx"):
            if importlib.util.find_spec(module) is None:
                return False, f"the {module!r} package is not installed, so mesh mode cannot run"
        if paths.find_vendor_file("three.module.js") is None:
            return False, "the vendored three.js files were not found, so the mesh stage cannot load"
        return True, ""

    # -- rows --------------------------------------------------------------

    def rows(self, intersect: bool) -> list[dict[str, Any]]:
        """Sidebar rows, after ``--intersect`` and ``--keys-file`` restriction."""
        rows = self.tracks.rows(intersect)
        if self.keys_filter:
            rows = [r for r in rows if r["key"] in self.keys_filter]
        return rows

    def info(self) -> dict[str, Any]:
        payload = dict(self.tracks.info())
        payload.update(
            {
                "tool": TOOL,
                "mesh_available": self.mesh_available,
                "mesh_reason": self.mesh_reason,
                "smpl_model": paths.rel_to_repo(self.smpl_model) if self.smpl_model else "",
                "intersect_default": self.intersect_default,
                "keys_filter": len(self.keys_filter),
                "frame_stride": self.frame_stride,
                "max_frames": self.max_frames,
                "rows": len(self.rows(self.intersect_default)),
            }
        )
        return payload

    # -- mesh --------------------------------------------------------------

    @property
    def device(self) -> Any:
        if self._device is None:
            from toolkit import render_backends

            self._device = render_backends.resolve_device(self.device_name)
        return self._device

    def mesh(self, track_name: str, key: str) -> Any:
        """Compute -- or return the cached -- SMPL-X buffers for one track sample.

        Raises:
            MeshUnavailable: If mesh mode was already known to be unusable.
            KeyError: If the track or key is unknown.
        """
        if not self.mesh_available:
            raise MeshUnavailable(self.mesh_reason)
        cache_key = (track_name, key)
        if cache_key in self._mesh_cache:
            self._mesh_cache.move_to_end(cache_key)
            return self._mesh_cache[cache_key]

        from toolkit import render_backends

        root, rot = self.tracks.motion(track_name, key)
        label = next((t.label for t in self.tracks.tracks if t.name == track_name), track_name)
        data = render_backends.MeshViewerData.from_motion(
            root,
            rot,
            key=key,
            smpl_model=Path(self.smpl_model),
            device=self.device,
            input_label=f"{track_name}:{key}",
            title=f"{label} / {key}",
            source=f"track:{track_name}",
            frame_stride=self.frame_stride,
            max_frames=self.max_frames,
            batch_size=self.batch_size,
        )
        self._mesh_cache[cache_key] = data
        while len(self._mesh_cache) > MESH_CACHE_SIZE:
            self._mesh_cache.popitem(last=False)
        return data


class Handler(BaseHTTPRequestHandler):
    """Read-only HTTP surface of one :class:`ViewerService`.

    Routes: ``/`` and ``/index.html`` for the page, ``/api/info``,
    ``/api/list``, ``/api/sample``, ``/api/random``, ``/api/mesh`` and its three
    binary buffers, and ``/vendor/*.js`` for the vendored three.js files.
    Errors are returned as JSON with an HTTP status; nothing is ever written.
    """

    service: ViewerService

    def log_message(self, fmt: str, *args: Any) -> None:
        cli.log("[view_motion] " + fmt % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _bin(self, payload: bytes) -> None:
        self._send(200, payload, "application/octet-stream")

    @staticmethod
    def _flag(params: dict[str, list[str]], name: str, default: bool) -> bool:
        raw = params.get(name, [""])[0]
        if raw == "":
            return default
        return raw not in ("0", "false", "False", "no")

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's spelling
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)
        service = self.service
        try:
            if path in ("/", "/index.html"):
                self._send(200, read_asset("view_motion.html").encode("utf-8"),
                           "text/html; charset=utf-8")
                return
            if path.startswith("/vendor/"):
                name = path.rsplit("/", 1)[-1]
                found = paths.find_vendor_file(name)
                if found is None:
                    self._json({"error": f"vendored asset not available: {name}"}, 404)
                    return
                self._send(200, found.read_bytes(), "application/javascript")
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return

            if path == "/api/info":
                self._json(service.info())
                return
            if path == "/api/list":
                from toolkit import viewer_data

                intersect = self._flag(params, "intersect", service.intersect_default)
                payload = viewer_data.filter_rows(service.rows(intersect), params)
                payload["intersect"] = intersect
                self._json(payload)
                return
            if path == "/api/sample":
                key = unquote(params.get("key", [""])[0])
                try:
                    stride = max(1, int(params.get("stride", ["1"])[0]))
                except ValueError:
                    stride = 1
                self._json(service.tracks.sample(key, stride=stride))
                return
            if path == "/api/random":
                import random

                intersect = self._flag(params, "intersect", service.intersect_default)
                verb = params.get("verb", [""])[0]
                rows = [r for r in service.rows(intersect) if not verb or r.get("verb") == verb]
                if not rows:
                    self._json({"error": "no matching samples"}, 404)
                    return
                self._json({"key": random.choice(rows)["key"]})
                return
            if path.startswith("/api/mesh"):
                key = unquote(params.get("key", [""])[0])
                track = unquote(params.get("track", [""])[0])
                data = service.mesh(track, key)
                if path == "/api/mesh":
                    meta = dict(data.meta)
                    meta["track"] = track
                    self._json(meta)
                elif path == "/api/mesh/vertices.bin":
                    self._bin(data.vertices.tobytes(order="C"))
                elif path == "/api/mesh/joints.bin":
                    self._bin(data.joints.tobytes(order="C"))
                elif path == "/api/mesh/faces.bin":
                    self._bin(data.faces.reshape(-1).tobytes(order="C"))
                else:
                    self._json({"error": f"not found: {path}"}, 404)
                return

            self._json({"error": f"not found: {path}"}, 404)
        except MeshUnavailable as exc:
            self._json({"error": str(exc), "error_type": "MeshUnavailable"}, 503)
        except UnknownTrack as exc:
            # str() on a KeyError repr-quotes its argument; take the message itself.
            self._json({"error": exc.args[0], "error_type": "UnknownTrack"}, 404)
        except KeyError as exc:
            self._json({"error": f"key not found: {exc}"}, 404)
        except cli.ToolError as exc:
            self._json({"error": str(exc), "error_type": type(exc).__name__}, 400)
        except Exception as exc:  # noqa: BLE001 - one error surface for the browser
            self._json({"error": str(exc), "error_type": type(exc).__name__}, 500)


def build_parser() -> argparse.ArgumentParser:
    """Return this tool's argument parser.

    Kept separate from :func:`main` so the manifest generator can introspect the
    arguments without executing the tool.
    """
    parser = cli.new_parser(
        prog=ENTRY,
        description="Serve one browser viewer for motion banks, mesh comparison and EXP4 edit pairs.",
        epilog=(
            "Bank mode needs at least one --bank. Edit mode is switched on by --pairs-json and "
            "additionally needs --motion-dir; with no generated directory it degrades to "
            "reviewing the ground-truth pairs themselves."
        ),
    )
    cli.add_bank_arg(
        parser,
        help_text=(
            "Motion bank as NAME=PATH; NAME= may be omitted for a single bank. NAME becomes the "
            "stage label and gets one visibility checkbox and one colour. Repeatable."
        ),
    )
    parser.add_argument("--text-map", default="", metavar="PATH",
                        help="JSONL file mapping sample key or name to conditioning text, for "
                             "banks that carry no ::text entries of their own.")
    parser.add_argument("--event-cache", default="", metavar="PATH",
                        help="Event-cache JSON whose items supply local_text and caption for "
                             "event-level keys. Defaults to the repository cache when present.")
    parser.add_argument("--keys-file", default="", metavar="PATH",
                        help="Text file with one sample key per line; restricts the sidebar.")
    parser.add_argument("--intersect", action="store_true",
                        help="Show only the keys present in every bank.")
    parser.add_argument("--smpl-model", default="", metavar="PATH",
                        help="Neutral SMPL-X model NPZ. Needed only for mesh mode; skeleton mode "
                             "runs without it. Defaults to the repository path when present.")
    parser.add_argument("--joint-backend", default="approx", choices=["approx", "smpl_fk"],
                        help="Skeleton reconstruction: 'approx' is the model-free rest-skeleton "
                             "forward kinematics motionlab/viz_npz.py and the edit viewers use, and it "
                             "is what makes a large bank open instantly; 'smpl_fk' runs real SMPL "
                             "forward kinematics and needs --smpl-model. Both place the pelvis at "
                             "the stored root translation, so the two agree up to FK differences. "
                             "serve_qualitative_npz_picker.py and serve_rotroot135_compare.py "
                             "instead leave the SMPL pelvis rest offset in, so their joints sit a "
                             "constant (0.003, -0.351, 0.012) m away from these; that offset is "
                             "invisible in their own auto-fitted canvases but would misplace a "
                             "figure on this page's floor.")
    parser.add_argument("--device", default="auto",
                        help="Torch device for mesh mode: auto, cpu, or cuda:N.")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Maximum SMPL-X forward chunk size in mesh mode.")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Temporal subsampling step applied to mesh buffers.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Cap on mesh frames per sample; 0 means no cap.")
    parser.add_argument("--pairs-json", default="", metavar="PATH",
                        help="EXP4 edit-pair JSON array. Passing it switches on edit mode.")
    parser.add_argument("--motion-dir", default="", metavar="PATH",
                        help="Directory of raw motion16 ground-truth .npy files (edit mode).")
    parser.add_argument("--ec-dir", default="", metavar="PATH",
                        help="Directory of generated event-chain edit results (edit mode).")
    parser.add_argument("--fs-dir", default="", metavar="PATH",
                        help="Directory of generated full-sequence edit results (edit mode).")
    parser.add_argument("--ctx-dir", default="", metavar="PATH",
                        help="Directory of generated context-conditioned edit results (edit mode).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind. Anything other than 127.0.0.1 exposes the viewer "
                             "beyond this machine and prints a warning.")
    parser.add_argument("--port", type=int, default=8770,
                        help="Port to bind; 0 selects any free port.")
    parser.add_argument("--json", action="store_true",
                        help="Print exactly one JSON object on stdout describing the served page "
                             "and its URL, then serve. All logging goes to stderr.")
    return parser


def _resolve_optional(value: str) -> Path | None:
    return paths.resolve_under_repo(value) if value else None


def _build_service(args: argparse.Namespace) -> ViewerService:
    """Turn parsed arguments into a ready :class:`ViewerService`.

    Raises:
        UsageError: On an invalid flag combination.
        MissingInputError: If a required input is absent or unreadable.
    """
    # Both the mesh path (common.rotation_conversions) and the smpl_fk joint
    # backend (models.smpl_joint) are imported by bare top-level name, so the
    # legacy roots go on sys.path before anything else happens.
    paths.ensure_import_paths()

    # An explicit --smpl-model is kept even when it does not exist, so the mesh
    # probe can name the path the caller actually asked for.
    explicit_model = _resolve_optional(args.smpl_model)
    default_model = paths.default_smpl_model()
    if explicit_model is not None:
        smpl_model: Path | None = explicit_model
    elif default_model.is_file():
        smpl_model = default_model
    else:
        smpl_model = None
    if args.joint_backend == "smpl_fk" and (smpl_model is None or not Path(smpl_model).is_file()):
        raise cli.MissingInputError(
            "--joint-backend smpl_fk needs an SMPL-X model; pass --smpl-model or use "
            "--joint-backend approx, which needs no model"
        )

    keys_filter = bank_io.read_keys([], args.keys_file) if args.keys_file else []

    if args.pairs_json:
        from toolkit import edit_pairs

        if not args.motion_dir:
            raise cli.UsageError("--pairs-json needs --motion-dir, the ground-truth motion directory")
        if args.bank:
            raise cli.UsageError("--pairs-json and --bank are different modes; pass only one")
        gen_dirs: dict[str, Path] = {}
        for name, value in (("ec", args.ec_dir), ("fs", args.fs_dir), ("ctx", args.ctx_dir)):
            if value:
                directory = paths.resolve_under_repo(value)
                if not directory.is_dir():
                    raise cli.MissingInputError(
                        f"--{name}-dir not found: {paths.rel_to_repo(directory)}"
                    )
                gen_dirs[name] = directory
        paths.ensure_import_paths(include_motionlab=True)
        tracks: Any = edit_pairs.EditPairTracks(
            pairs_path=paths.resolve_under_repo(args.pairs_json),
            motion_dir=paths.resolve_under_repo(args.motion_dir),
            gen_dirs=gen_dirs,
            joint_backend=args.joint_backend,
            smpl_model_path=smpl_model,
        )
    else:
        from toolkit import viewer_data

        if not args.bank:
            raise cli.UsageError("no --bank given; pass at least one bank, or --pairs-json for edit mode")
        specs = bank_io.parse_bank_specs(args.bank)
        event_cache = _resolve_optional(args.event_cache)
        if event_cache is None:
            event_cache = paths.find_event_cache("test")
        elif not event_cache.is_file():
            raise cli.MissingInputError(f"--event-cache not found: {paths.rel_to_repo(event_cache)}")
        text_map_path = _resolve_optional(args.text_map)
        if text_map_path is not None and not text_map_path.is_file():
            raise cli.MissingInputError(f"--text-map not found: {paths.rel_to_repo(text_map_path)}")
        tracks = viewer_data.BankTracks(
            specs=specs,
            text_map=bank_io.load_text_jsonl(text_map_path),
            event_items=bank_io.load_event_items(event_cache),
            joint_backend=args.joint_backend,
            smpl_model_path=smpl_model,
        )

    return ViewerService(
        tracks=tracks,
        smpl_model=smpl_model,
        device_name=args.device,
        batch_size=int(args.batch_size),
        frame_stride=int(args.frame_stride),
        max_frames=int(args.max_frames),
        keys_filter=keys_filter,
        intersect_default=bool(args.intersect),
    )


def main(argv: list[str] | None = None) -> int:
    """Build the viewer service and serve it until interrupted.

    Returns:
        ``0`` on a clean shutdown, ``2`` on a usage error, ``3`` when a required
        input is missing or unreadable, ``1`` on anything else.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)

    def fail(exc: Exception, exit_code: int) -> int:
        payload = {
            "tool": TOOL,
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "exit_code": exit_code,
        }
        if as_json:
            cli.emit_json(payload)
        else:
            cli.log(f"[{TOOL}] {type(exc).__name__}: {exc}")
        return exit_code

    try:
        service = _build_service(args)
    except cli.ToolError as exc:
        return fail(exc, exc.exit_code)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
        return fail(exc, cli.EXIT_MISSING_INPUT)
    except Exception as exc:  # noqa: BLE001 - one exit-code surface
        return fail(exc, cli.EXIT_ERROR)

    Handler.service = service
    if args.host != "127.0.0.1":
        cli.log(f"[{TOOL}] warning: binding {args.host} exposes this viewer beyond this machine")

    # An out-of-range port is a bad flag value, so it has to come back as a
    # usage error with the one JSON object the contract promises. ``bind`` raises
    # OverflowError rather than OSError for it, which is not a subclass, so
    # checking the range up front is the only way to keep the two apart from a
    # port that is merely already in use.
    if not 0 <= int(args.port) <= 65535:
        return fail(cli.UsageError(f"--port must be between 0 and 65535, got {args.port}"), cli.EXIT_USAGE)
    try:
        server = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    except OSError as exc:
        return fail(exc, cli.EXIT_ERROR)
    port = server.server_address[1]
    url = f"http://{args.host}:{port}"
    info = service.info()

    if as_json:
        cli.emit_json(
            {
                "tool": TOOL,
                "status": "serving",
                "url": url,
                "host": args.host,
                "port": int(port),
                "mode": info["mode"],
                "tracks": info["tracks"],
                "rows": info["rows"],
                "union_keys": info["union_keys"],
                "common_keys": info["common_keys"],
                "intersect": bool(args.intersect),
                "joint_backend": info["joint_backend"],
                "mesh_available": info["mesh_available"],
                "mesh_reason": info["mesh_reason"],
                "exit_code": cli.EXIT_OK,
            }
        )

    cli.log(f"[{TOOL}] mode   : {info['mode']}")
    for track in info["tracks"]:
        cli.log(f"[{TOOL}] track  : {track['name']} ({track['count']} samples) {track['source']}")
    cli.log(f"[{TOOL}] samples: {info['rows']} shown, {info['common_keys']} shared by every track")
    cli.log(f"[{TOOL}] mesh   : {'available' if info['mesh_available'] else 'off - ' + info['mesh_reason']}")
    cli.log(f"[{TOOL}] address: {url}")
    cli.log(f"[{TOOL}] SSH forwarding: ssh -L {port}:localhost:{port} <host>")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        cli.log(f"[{TOOL}] stopped")
    finally:
        server.server_close()
    return cli.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
