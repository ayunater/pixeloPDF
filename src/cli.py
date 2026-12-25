"""Command line for the installed app and a source checkout.

Works from any working directory because every path comes from ``src.paths``
(app storage, bundle data or project root) and the command never imports a
module relative to the shell's current folder.

Installed app (after the installer adds the app folder to PATH):

    pixeloPDF rebuild-text --force
    pixeloPDF rebuild-visual --force
    pixeloPDF delete-cache
    pixeloPDF cache-info

Source checkout: ``"C:\\Projects\\pixelopdf\\pixeloPDF.cmd" rebuild-text --force``
"""

from __future__ import annotations

import argparse
import json
import sys

from src import rebuild, settings, vision_env


def _print_summary(kind: str, result: dict) -> None:
    if kind == "text":
        summary = result.get("summary") or {}
        print(
            f"text rebuild: {summary.get('files', 0)} document(s), "
            f"{summary.get('chunks', 0)} chunks embedded with {result.get('model')} "
            f"({result.get('chunks_written', 0)} chunk file(s) regenerated, "
            f"{result.get('seconds', 0)} s)"
        )
        for item in result.get("skipped") or []:
            print(f"  skipped {item.get('doc_id') or item.get('path')}: {item.get('reason')}")
        return
    if kind == "visual":
        print(
            f"page-image rebuild: {len(result.get('documents') or [])} document(s), "
            f"{result.get('pages', 0)} page(s) encoded with {result.get('model')} "
            f"({result.get('seconds', 0)} s)"
        )
        for item in result.get("skipped") or []:
            print(f"  skipped {item.get('doc_id') or item.get('path')}: {item.get('reason')}")
        for item in result.get("failed") or []:
            print(f"  failed {item.get('doc_id') or item.get('path')}: {item.get('reason')}")
        return
    if result.get("deleted"):
        mb = float(result.get("freed_bytes") or 0) / (1024 * 1024)
        print(f"deleted {kind} index at {result.get('path')} ({mb:.1f} MB freed)")
        return
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pixeloPDF",
        description="Rebuild or clear pixelopdf indexes and the image-model cache.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    text = sub.add_parser("rebuild-text", help="re-chunk and re-embed the text index")
    text.add_argument("--force", action="store_true", help="re-embed every chunk")
    text.add_argument("--model", default=None, help="override settings.embed_model")
    text.add_argument("--batch-size", type=int, default=128)

    visual = sub.add_parser("rebuild-visual", help="re-encode all page images")
    visual.add_argument("--force", action="store_true", help="re-encode every page")
    visual.add_argument("--model", default=None, help="override settings.vision_model")
    visual.add_argument("--device", default=None, help="auto, xpu, cuda or cpu")
    visual.add_argument("--dpi", type=int, default=120)
    visual.add_argument("--batch-size", type=int, default=2)

    both = sub.add_parser("rebuild", help="rebuild the text index, then page images")
    both.add_argument("--force", action="store_true", help="rebuild everything")

    sub.add_parser("delete-text", help="delete saved text chunks and vectors")
    sub.add_parser("delete-visual", help="delete saved page-image vectors")
    sub.add_parser("delete-cache", help="delete the app-owned image-model cache")
    sub.add_parser("cache-info", help="show where the image model is stored")

    args = parser.parse_args(argv)

    try:
        if args.command == "rebuild-text":
            result = rebuild.rebuild_text(
                model=args.model,
                batch_size=args.batch_size,
                force=bool(args.force),
                quiet=False,
            )
            _print_summary("text", result)
            return 0
        if args.command == "rebuild-visual":
            shown = {"next": 0}

            def show(event: dict) -> None:
                total = int(event.get("total") or 0)
                done = int(event.get("done") or 0)
                stage = event.get("stage") or "visual"
                message = str(event.get("message") or "")
                if stage != "visual":
                    print(f"  {stage}: {done}/{total} {message}".rstrip(), flush=True)
                    return
                if done >= total or done >= shown["next"]:
                    print(f"  page images: {done}/{total} {message}".rstrip(), flush=True)
                    shown["next"] = done + max(total // 10, 1)

            result = rebuild.rebuild_visual(
                model=args.model,
                device=args.device,
                dpi=args.dpi,
                batch_size=args.batch_size,
                progress=show,
            )
            _print_summary("visual", result)
            return 0
        if args.command == "rebuild":
            text_result = rebuild.rebuild_text(force=bool(args.force), quiet=False)
            _print_summary("text", text_result)
            visual_result = rebuild.rebuild_visual()
            _print_summary("visual", visual_result)
            return 0
        if args.command == "delete-text":
            _print_summary("text", rebuild.delete_text_index())
            return 0
        if args.command == "delete-visual":
            _print_summary("visual", rebuild.delete_visual_index())
            return 0
        if args.command == "delete-cache":
            _print_summary("cache", rebuild.delete_cache())
            return 0
        if args.command == "cache-info":
            model = str(settings.get("vision_model") or "")
            info = vision_env.resolve_vision_cache(model)
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0 if not info.get("error") else 2
    except (rebuild.RebuildError, rebuild.RebuildCancelled) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
