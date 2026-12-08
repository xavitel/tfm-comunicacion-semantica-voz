# Resultados Fase 2B-Lite · run `phase2b-lite-20260902T2150Z`

Transmisión adaptativa MIMI (política congelada de 2A, `MIMI-LAYERED-v2` por paquetes de 160 ms) bajo pérdidas de paquetes
IID y Gilbert (5 % y 10 %, 3 semillas), con Opus 6/12/24 kbit/s bajo la misma máscara temporal base. Solo datos públicos
(MInDS-14 / FLEURS de la Fase 1). Informe: `work/claude-runs/phase2b-lite-loss-resilience.md`.

| Ruta | Contenido |
|---|---|
| `plan/plan.json`, `plan/masks.jsonl` | Plan fijado antes de decodificar: condiciones, semillas, criterios a priori (G0, H1, H2, H3), especificación del contenedor y máscaras por audio × condición × semilla × franja (hash `48e1c066…`). |
| `run/` | Copia del paquete remoto sin WAV: `generation_report.json` (puerta G0, tamaños de paquete Opus, K por frame), `variants/asr_jobs.jsonl`, `asr/lossy.jsonl` (8 400 transcripciones, 1 repetición), `asr/lossy_spot3.jsonl` (10 trabajos × 3), `SHA256SUMS` remoto (incluye los WAV), `logs/`. |
| `eval/` | `summary.json`, `SUMMARY.md`, `rows.csv` (audio × realización × brazo), `by_condition_arm.csv`, `bytes_matched.json`, `hypotheses.json`, figuras. |
| `gallery/` | Ejemplos de escucha de la realización `ge10__s1` con `index.md`. |
| `verification/verification.json` | Puertas del verificador. |
| `s3-download/` | Hashes de los tarballs descargados. Los 8 400 WAV (`…-wavs.tgz`) quedan en S3 `listen/phase2b-lite-20260902T2150Z/` y no se conservan en local salvo la galería. |
| `driver/`, `logs/` | Driver SSM y salidas. |
| `code/` | Instantánea del código usado. |
| `SHA256SUMS` | Hashes del directorio local. |
