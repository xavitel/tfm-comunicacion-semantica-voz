"""Fase 2A · Trabajo AWS aislado para el corpus privado curado (snapshot ``included``), con el patrón seguro del curador.

Protocolo (ningún audio, transcripción, nombre original ni metadato privado viaja por SSM; solo identificadores
opacos ``clip-NNNNNN`` y líneas de estado):

1. Verifica el snapshot (``SHA256SUMS`` + manifiesto) y que todos los clips tengan ``usage_authorized: true`` y
   ``publication_allowed: false``; opcionalmente cruza con la base del curador que siguen ``included``.
2. Prepara ``jobs/<job-id>/upload/`` con ``clips/<clip_id>.wav``, un manifiesto sin texto (``private_manifest.jsonl``)
   y ``SHA256SUMS``; nunca nombres de fichero originales.
3. Pre-vuelo del curador (identidad, instancia Online, put/get/rm/ls con marcador en ambos prefijos).
4. Sube cifrado (SSE-AES256) a ``s3://<bucket>/inputs/spanish/curator/<job-id>/``.
5. SSM: guion bash en base64 que descarga, verifica hashes, genera variantes (MIMI K=1,2,4,8 y Opus 6/12/24, venv
   MIMI) y transcribe ×3 (venv-asr) en un directorio efímero ``/root/voiceexp-phase2/private-jobs/<job-id>`` (modo
   700), empaqueta resultados, los sube cifrados a ``listen/curator/<job-id>/`` y borra el directorio (``REMOTE_CLEAN``).
6. Descarga ``results.tgz``, verifica su SHA-256, lo extrae bajo ``private/`` (solo local) y **limpia** ambos prefijos
   S3 verificando con ``ls``; comprueba por SSM que el directorio remoto no existe. Escribe un recibo sin datos privados.
La limpieza se ejecuta también si algo falla.
"""

from __future__ import annotations

import argparse
import base64
import json
import secrets
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXPLORER_SRC = ROOT.parent / "voice-manifold-explorer" / "src"
if EXPLORER_SRC.is_dir():
    sys.path.insert(0, str(EXPLORER_SRC))

from largesc_mimi_lab import phase1 as p1  # noqa: E402

BUCKET = "largesc-lab-154281998833-20260812"
INSTANCE = "i-0d42b6d90be4caf04"
REGION = "eu-south-2"
INPUT_PREFIX = "inputs/spanish/curator"
OUTPUT_PREFIX = "listen/curator"
REMOTE_ROOT = "/root/voiceexp-phase2/private-jobs"
FORBIDDEN_PATTERNS = ("C:\\", "C:/", "Users\\", "Users/", "/home/", "Javier", "Espejo")
#: Inyección de la CLI para pruebas (callable sin argumentos que devuelve un AwsCli); None = CLI real.
CLI_FACTORY = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", required=True, help="exports/<dataset-id> del curador")
    parser.add_argument("--out-dir", required=True, help="Directorio private/ de los resultados de Fase 2A")
    parser.add_argument("--db", default=None, help="curator.sqlite3 para cruzar que los clips siguen 'included' (solo lectura)")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--phase1-code", default="/root/voiceexp-phase1/phase1-20260902T1630Z/code", help="Código de Fase 1 ya presente en la VM")
    parser.add_argument("--timeout-seconds", type=int, default=1500)
    parser.add_argument("--dry-run", action="store_true", help="Solo verificar snapshot y preparar el stage local; no toca AWS")
    return parser


def new_job_id() -> str:
    return f"job-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(2)}"


# --------------------------------------------------------------------------- #
# Snapshot → manifiesto sin texto
# --------------------------------------------------------------------------- #
def load_snapshot(snapshot: Path, db_path: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from corpus_curator.export import verify_snapshot

    problems = verify_snapshot(snapshot)
    if problems:
        raise SystemExit(f"Snapshot inválido: {problems[:5]}")
    rows = p1.read_jsonl(snapshot / "manifest.jsonl")
    bad = [r["clip_id"] for r in rows if not (r.get("usage_authorized") is True and r.get("publication_allowed") is False and r.get("reference_status") == "human_verified")]
    if bad:
        raise SystemExit(f"Clips sin autorización/estado adecuado en el snapshot: {bad}")
    check: dict[str, Any] = {"snapshot": snapshot.name, "verify_snapshot_problems": 0, "clips": len(rows), "usage_authorized_all": True, "publication_allowed_all_false": True}
    if db_path:
        import sqlite3

        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        included = {r[0]: r[1] for r in con.execute("select id, clip_sha256 from clip where status='included'")}
        not_included = [r["clip_id"] for r in rows if r["clip_id"] not in included]
        hash_mismatch = [r["clip_id"] for r in rows if included.get(r["clip_id"]) not in (None, r["clip_sha256"])]
        if not_included or hash_mismatch:
            raise SystemExit(f"El snapshot no coincide con los clips 'included' actuales: no incluidos {not_included}, hash distinto {hash_mismatch}")
        check.update({"db_included_count": len(included), "snapshot_is_exactly_db_included": set(included) == {r["clip_id"] for r in rows}})
    return rows, check


def build_private_manifest(rows: list[dict[str, Any]], snapshot: Path) -> list[dict[str, Any]]:
    """Filas mínimas para ``phase1-generate-variants.py``: identificadores opacos y hashes; sin transcripciones."""
    out = []
    for r in sorted(rows, key=lambda x: x["clip_id"]):
        wav = snapshot / r["audio"]
        if p1.sha256_file(wav) != r["clip_sha256"]:
            raise SystemExit(f"Hash del clip {r['clip_id']} no coincide con el manifiesto")
        info = sf.info(str(wav))
        out.append({"sample_id": r["clip_id"], "dataset": "private", "role": "eval", "canonical_file": f"clips/{r['clip_id']}.wav", "canonical_sha256": r["clip_sha256"], "canonical_samples": int(info.frames), "canonical_sample_rate": int(info.samplerate), "duration_seconds": info.frames / info.samplerate, "intent": None, "reference_text_normalized": "", "reference_kind": "withheld_private", "gender": None})
    return out


def sanitize_cli_args(args: list[str]) -> list[str]:
    """Sustituye rutas locales absolutas (que contienen el nombre de usuario) por su nombre base o ``<local-path>``."""
    out: list[str] = []
    for arg in args:
        text = str(arg)
        if text.startswith("s3://"):
            out.append(text)
        elif text.startswith("file://"):
            out.append("file://<local-params>")
        elif "\\" in text or text.startswith("/") or (len(text) > 2 and text[1:3] in (":/", ":\\")):
            base = text.replace("\\", "/").rstrip("/").split("/")[-1]
            out.append(f"<local-path>/{base}" if base else "<local-path>")
        else:
            out.append(text)
    return out


def scan_sanitized(text: str, patterns: tuple[str, ...] = FORBIDDEN_PATTERNS) -> list[str]:
    lowered = text.casefold()
    return [p for p in patterns if p.casefold() in lowered]


def stage(job_dir: Path, snapshot: Path, manifest_rows: list[dict[str, Any]]) -> Path:
    upload = job_dir / "upload"
    if upload.exists():
        shutil.rmtree(upload)
    (upload / "clips").mkdir(parents=True)
    sums = []
    for r in manifest_rows:
        src = snapshot / "audio" / "clips" / f"{r['sample_id']}.wav"
        dst = upload / "clips" / f"{r['sample_id']}.wav"
        shutil.copyfile(src, dst)
        sums.append((p1.sha256_file(dst), f"clips/{r['sample_id']}.wav"))
    p1.write_jsonl(upload / "private_manifest.jsonl", manifest_rows)
    text = (upload / "private_manifest.jsonl").read_text(encoding="utf-8")
    hits = scan_sanitized(text)
    if hits:
        raise SystemExit(f"El manifiesto de subida contiene patrones prohibidos: {hits}")
    sums.append((p1.sha256_file(upload / "private_manifest.jsonl"), "private_manifest.jsonl"))
    # Bytes con "\n" explícito: en Windows write_text convertiría a "\r\n" y `sha256sum -c` fallaría en la VM.
    (upload / "SHA256SUMS").write_bytes("".join(f"{d}  {n}\n" for d, n in sums).encode("utf-8"))
    return upload


# --------------------------------------------------------------------------- #
# Guion remoto (solo líneas de estado)
# --------------------------------------------------------------------------- #
def build_remote_script(job_id: str, phase1_code: str) -> str:
    remote_dir = f"{REMOTE_ROOT}/{job_id}"
    in_uri = f"s3://{BUCKET}/{INPUT_PREFIX}/{job_id}/"
    out_uri = f"s3://{BUCKET}/{OUTPUT_PREFIX}/{job_id}/"
    return "\n".join(
        [
            "#!/bin/bash",
            "set -u",
            f'R="{remote_dir}"',
            f'case "$R" in {REMOTE_ROOT}/job-*) ;; *) echo STAGE=bad_dir; exit 2;; esac',
            "trap 'cd / 2>/dev/null; rm -rf \"$R\"' TERM INT HUP",
            'umask 077; mkdir -p "$R" && chmod 700 "$R" && cd "$R" || { echo STAGE=mkdir_failed; exit 3; }',
            'RC=""',
            "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
            "AUX=/root/voiceexp-phase1/envs/venv-aux/bin/python",
            "ASR=/root/voiceexp-phase1/envs/venv-asr/bin/python",
            "SITE=/root/voiceexp-phase1/envs/venv-asr/lib/python3.11/site-packages",
            "VMIMI=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python",
            f"CODE={phase1_code}",
            "echo STAGE=download",
            f'aws s3 cp --recursive "{in_uri}" . --region {REGION} >/dev/null 2>&1 || {{ echo STAGE=download_failed; RC=4; }}',
            'if [ -z "$RC" ]; then sha256sum -c SHA256SUMS --quiet >/dev/null 2>&1 || { echo STAGE=checksum_failed; RC=5; }; fi',
            'if [ -z "$RC" ]; then echo STAGE=generate; (cd "$CODE" && $VMIMI scripts/phase1-generate-variants.py --run-dir "$R" --manifest "$R/private_manifest.jsonl" --device cuda:0 --truncation-check-count 4) > "$R/generate.log" 2>&1 || { echo STAGE=generate_failed; RC=6; }; fi',
            'if [ -z "$RC" ]; then echo STAGE=asr; (cd "$CODE" && LD_LIBRARY_PATH="$SITE/nvidia/cublas/lib:$SITE/nvidia/cudnn/lib" $ASR scripts/phase1-asr.py --run-dir "$R" --jobs variants/asr_jobs_campaign.jsonl --output asr/campaign.jsonl --repetitions 3) > "$R/asr.log" 2>&1 || { echo STAGE=asr_failed; RC=7; }; fi',
            "echo STAGE=package",
            'cd "$R" && find variants asr generate.log asr.log -type f 2>/dev/null | sort | xargs sha256sum > RESULTS.SHA256SUMS 2>/dev/null',
            'tar czf results.tgz variants asr generate.log asr.log RESULTS.SHA256SUMS 2>/dev/null; sha256sum results.tgz | awk \'{print $1}\' > results.sha256',
            "echo STAGE=upload",
            f'aws s3 cp results.tgz "{out_uri}results.tgz" --sse AES256 --region {REGION} >/dev/null 2>&1 || echo STAGE=upload_failed',
            f'aws s3 cp results.sha256 "{out_uri}results.sha256" --sse AES256 --region {REGION} >/dev/null 2>&1 || echo STAGE=upload_failed',
            "echo STAGE=cleanup",
            'cd / && rm -rf "$R"',
            'if [ -e "$R" ]; then echo REMOTE_CLEAN=0; else echo REMOTE_CLEAN=1; fi',
            "echo RC=${RC:-0}",
            "exit ${RC:-0}",
        ]
    ) + "\n"


def ssm_wrapper(job_id: str, script: str) -> str:
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    tmp = f"/tmp/{job_id}.sh"
    return f"echo {encoded} | base64 -d > {tmp} && bash {tmp}; rc=$?; rm -f {tmp}; exit $rc"


def parse_status(stdout: str) -> dict[str, Any]:
    from corpus_curator.asr.aws_remote_job import parse_status_lines

    return parse_status_lines(stdout)


# --------------------------------------------------------------------------- #
# Orquestación
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    snapshot = Path(args.snapshot).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    job_id = args.job_id or new_job_id()
    job_dir = out_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"kind": "phase2a-private-job-receipt", "job_id": job_id, "created_utc": p1.utc_now_iso(), "snapshot": snapshot.name, "bucket": BUCKET, "instance_id": INSTANCE, "input_prefix": f"{INPUT_PREFIX}/{job_id}/", "output_prefix": f"{OUTPUT_PREFIX}/{job_id}/", "remote_dir": f"{REMOTE_ROOT}/{job_id}", "stages": [], "status": None, "message": "", "s3_clean": None, "s3_remaining": [], "remote_clean": None, "remote_clean_verified_by_test": None, "results_sha256": None, "cli_calls": 0}
    rows, check = load_snapshot(snapshot, Path(args.db) if args.db else None)
    receipt["snapshot_check"] = check
    manifest_rows = build_private_manifest(rows, snapshot)
    receipt["clips"] = [r["sample_id"] for r in manifest_rows]
    receipt["total_audio_seconds"] = sum(r["duration_seconds"] for r in manifest_rows)
    upload_dir = stage(job_dir, snapshot, manifest_rows)
    receipt["staged_files"] = len(list(upload_dir.rglob("*")))
    if args.dry_run:
        receipt["status"] = "dry_run"
        p1.write_json(job_dir / "receipt.json", receipt)
        print(json.dumps({"status": "dry_run", "job_id": job_id, "clips": len(manifest_rows), "staged": receipt["staged_files"]}, indent=2))
        return 0

    from corpus_curator.asr.aws_cli import AwsCli, AwsCliError
    from corpus_curator.asr.aws_preflight import run_preflight

    cli = CLI_FACTORY() if CLI_FACTORY is not None else AwsCli(region=REGION)
    in_uri = f"s3://{BUCKET}/{INPUT_PREFIX}/{job_id}/"
    out_uri = f"s3://{BUCKET}/{OUTPUT_PREFIX}/{job_id}/"
    results_dir = out_dir / "vm-results"
    status_parsed: dict[str, Any] = {"stages": [], "remote_clean": None, "rc": None, "unexpected_lines": 0}
    ssm_status = None
    try:
        report = run_preflight(cli, job_id, instance_id=INSTANCE, bucket=BUCKET, workdir=job_dir / "preflight")
        receipt["preflight"] = {"ok": report.ok, "checks": [{"name": c.name, "ok": c.ok} for c in report.checks]}
        if not report.ok:
            receipt["status"] = "preflight_failed"
            receipt["message"] = report.summary()
            raise RuntimeError("preflight")
        receipt["stages"].append("upload_inputs")
        cli.s3_cp(str(upload_dir), in_uri, recursive=True)
        script = build_remote_script(job_id, args.phase1_code)
        (job_dir / "remote.sh").write_text(script, encoding="utf-8")
        command_id = cli.ssm_send_command(INSTANCE, [ssm_wrapper(job_id, script)], args.timeout_seconds, comment=f"voiceexp-phase2a private {job_id}")
        receipt["command_id"] = command_id
        invocation = cli.ssm_wait(command_id, INSTANCE, args.timeout_seconds + 120)
        ssm_status = str(invocation.get("Status", ""))
        status_parsed = parse_status(str(invocation.get("StandardOutputContent", "")))
        receipt["stages"] += status_parsed["stages"]
        receipt["ssm_status"] = ssm_status
        receipt["rc"] = status_parsed["rc"]
        receipt["remote_clean"] = status_parsed["remote_clean"]
        receipt["unexpected_ssm_lines"] = status_parsed["unexpected_lines"]
        results_dir.mkdir(parents=True, exist_ok=True)
        cli.s3_cp(out_uri + "results.tgz", str(job_dir / "results.tgz"))
        cli.s3_cp(out_uri + "results.sha256", str(job_dir / "results.sha256"))
        expected = (job_dir / "results.sha256").read_text(encoding="utf-8").split()[0]
        actual = p1.sha256_file(job_dir / "results.tgz")
        receipt["results_sha256"] = actual
        receipt["results_sha256_verified"] = expected == actual
        if expected != actual:
            raise RuntimeError("El SHA-256 de results.tgz no coincide")
        with tarfile.open(job_dir / "results.tgz", "r:gz") as tar:
            tar.extractall(results_dir, filter="data")
        receipt["results_files"] = len(list(results_dir.rglob("*")))
        receipt["status"] = "done" if ssm_status == "Success" and status_parsed["rc"] == 0 else "failed"
        if receipt["status"] != "done":
            receipt["message"] = f"SSM {ssm_status}, RC={status_parsed['rc']}, última etapa {status_parsed['stages'][-1] if status_parsed['stages'] else '?'}"
    except (AwsCliError, RuntimeError, OSError, tarfile.TarError) as exc:
        receipt["status"] = receipt.get("status") or "failed"
        receipt["message"] = f"{receipt.get('message', '')} {type(exc).__name__}: {exc}".strip()
    finally:
        remaining: list[str] = []
        for uri in (in_uri, out_uri):
            try:
                cli.s3_rm(uri, recursive=True)
            except AwsCliError as exc:
                remaining.append(f"{uri} rm-error {exc}")
        for uri in (in_uri, out_uri):
            try:
                remaining += cli.s3_ls(uri, recursive=True)
            except AwsCliError as exc:
                remaining.append(f"{uri} ls-error {exc}")
        receipt["s3_clean"] = not remaining
        receipt["s3_remaining"] = remaining
        try:
            check_id = cli.ssm_send_command(INSTANCE, [f'if [ -e {REMOTE_ROOT}/{job_id} ]; then echo REMOTE_CLEAN=0; else echo REMOTE_CLEAN=1; fi; rm -rf /tmp/{job_id}.sh; echo RC=0'], 120, comment=f"voiceexp-phase2a verify-clean {job_id}")
            inv = cli.ssm_wait(check_id, INSTANCE, 180)
            parsed = parse_status(str(inv.get("StandardOutputContent", "")))
            receipt["remote_clean_verified_by_test"] = parsed["remote_clean"]
            if parsed["remote_clean"] is False:
                cli.ssm_send_command(INSTANCE, [f"rm -rf {REMOTE_ROOT}/{job_id}; if [ -e {REMOTE_ROOT}/{job_id} ]; then echo REMOTE_CLEAN=0; else echo REMOTE_CLEAN=1; fi"], 120, comment=f"voiceexp-phase2a force-clean {job_id}")
        except AwsCliError as exc:
            receipt["remote_clean_verified_by_test"] = None
            receipt["message"] += f" (verificación remota fallida: {exc})"
        shutil.rmtree(upload_dir, ignore_errors=True)
        shutil.rmtree(job_dir / "preflight", ignore_errors=True)
        if receipt["status"] == "done" and not (receipt["s3_clean"] and receipt["remote_clean_verified_by_test"] is True):
            receipt["status"] = "cleanup_failed"
        receipt["cli_calls"] = len(cli.calls)
        receipt["cli_call_args"] = [{"at": c.at, "args": sanitize_cli_args(c.args), "returncode": c.returncode} for c in cli.calls]
        receipt["finished_utc"] = p1.utc_now_iso()
        p1.write_json(job_dir / "receipt.json", receipt)
    print(json.dumps({k: receipt.get(k) for k in ("job_id", "status", "message", "stages", "rc", "s3_clean", "s3_remaining", "remote_clean", "remote_clean_verified_by_test", "results_sha256_verified", "results_files", "clips")}, ensure_ascii=False, indent=2, default=str))
    return 0 if receipt["status"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
