"""E01 · Anexo 01 · Descarga (con red, una sola vez) y verificación del segundo receptor ASR en la revisión fijada.

Descarga con ``huggingface_hub.snapshot_download`` solo los ficheros de ``e01a1.RECEIVER['allow_patterns']`` de la
revisión fijada (excluye ``language_model/``, ``alphabet.json`` y pesos flax/tf/safetensors), comprueba que la revisión
resuelta coincide con la fijada y que tamaño y SHA-256 de cada fichero coinciden con los fijados en ``e01a1.RECEIVER``.
Con ``--local-files-only`` solo verifica la caché, sin red. Escribe un informe JSON y sale con 1 si algo no coincide.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from largesc_mimi_lab import e01a1  # noqa: E402
from largesc_mimi_lab import phase1 as p1  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", required=True, help="informe JSON (p. ej. $R/asr/w2v/model_fetch.json)")
    parser.add_argument("--cache-dir", default=None, help="caché del Hub (por defecto la del usuario)")
    parser.add_argument("--local-files-only", action="store_true", help="no usar la red: solo verificar la caché")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    receiver = e01a1.RECEIVER
    report: dict[str, Any] = {
        "kind": "e01a1-fetch-model",
        "amendment_id": e01a1.AMENDMENT_ID,
        "started_utc": p1.utc_now_iso(),
        "repo_id": receiver["repo_id"],
        "revision_pinned": receiver["revision"],
        "allow_patterns": receiver["allow_patterns"],
        "ignore_patterns": receiver["ignore_patterns"],
        "local_files_only": bool(args.local_files_only),
        "status": "not_started",
        "errors": [],
    }
    ok = False
    try:
        import huggingface_hub
        from huggingface_hub import HfApi, snapshot_download

        report["huggingface_hub"] = huggingface_hub.__version__
        if not args.local_files_only:
            info = HfApi().model_info(receiver["repo_id"], revision=receiver["revision"])
            report["revision_resolved_remote"] = info.sha
        t0 = time.perf_counter()
        # max_workers=1: descarga secuencial (un fichero domina el tiempo); evita la carrera de huggingface_hub al
        # comprobar enlaces simbólicos en Windows sin privilegios (WinError 1314). En Linux no cambia nada.
        path = snapshot_download(repo_id=receiver["repo_id"], revision=receiver["revision"], allow_patterns=receiver["allow_patterns"], ignore_patterns=receiver["ignore_patterns"], cache_dir=args.cache_dir, local_files_only=args.local_files_only, max_workers=1)
        report["download_seconds"] = time.perf_counter() - t0
        check = e01a1.verify_snapshot(path, receiver)
        report["snapshot"] = check
        remote_ok = args.local_files_only or report.get("revision_resolved_remote") == receiver["revision"]
        ok = bool(check["ok"] and remote_ok)
        report["status"] = "passed" if ok else "failed"
        if not remote_ok:
            report["errors"].append("la revisión resuelta en el Hub no coincide con la fijada")
        if not check["ok"]:
            report["errors"].append("instantánea distinta de la fijada (revisión, tamaño o SHA-256)")
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}"[:500])
    report["ok"] = ok
    report["finished_utc"] = p1.utc_now_iso()
    p1.write_json(Path(args.report), report)
    print(json.dumps({"ok": ok, "status": report["status"], "snapshot_dir": report.get("snapshot", {}).get("snapshot_dir"), "files": {k: v.get("ok") for k, v in report.get("snapshot", {}).get("files", {}).items()}, "errors": report["errors"]}, ensure_ascii=False, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
