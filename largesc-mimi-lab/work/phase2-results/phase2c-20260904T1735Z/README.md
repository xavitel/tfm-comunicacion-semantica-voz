# Resultados Fase 2C · run `phase2c-20260904T1735Z`

Protección desigual del tier 1 de MIMI (contenedor `MIMI-LAYERED-v3`, protocolo congelado en `work/phase2c-prep/protocol.json`)
bajo las 12 realizaciones de pérdidas de 2B-Lite. Solo datos públicos (MInDS-14 / FLEURS de la Fase 1). Informe:
`work/claude-runs/phase2c-tier1-protection.md`.

| Ruta | Contenido |
|---|---|
| `driver/` | `ssm-lib.sh`, ventana 1 (`remote-p2c-10-stimuli-smoke-diag.sh`: recuperación de WAV de validación para 2H-0, smoke R4/R5, diagnóstico R2 + identidades + ASR), ventana 2 (`remote-p2c-20-main.sh`: matriz principal + ASR + empaquetado). |
| `r3_decision.json` | Aplicación local de la regla R3 congelada sobre el diagnóstico «tier 1 perfecto» (lectura 2: campaña completa). |
| `run/` | Copia del paquete remoto sin WAV: `generation_report_{smoke,diagnostic,main}.json` (identidades, recepción por realización, Opus-FEC), `asr/{smoke,diagnostic,main,main_spot3}.jsonl`, `variants/asr_jobs_*.jsonl`, `SHA256SUMS` remoto, `logs/`. |
| `eval/` | `summary.json`, `SUMMARY.md`, `rows.csv`, `by_condition_arm.csv`, `contrasts.json`, `gates.json`, figuras. |
| `verification/` | Puertas del verificador. |
| `s3-download/` | Hashes de los tarballs descargados. Los WAV (`…-wavs.tgz`) quedan en S3 `listen/phase2c-20260904T1735Z/`. |
| `code/` | Instantánea del código usado. |
| `SHA256SUMS` | Hashes del directorio local. |

Brazos: F8 (K=8 sin protección, histórico 2B-Lite), R8 (repetición diferida del tier 1), U8 (control uniforme, mismos bytes y calendario),
X8 (XOR secundario), T1P (diagnóstico: tier 1 entregado perfectamente), A0 (adaptativa histórica), AR / AX (adaptativa con tier 1 protegido),
O6 (Opus 6k histórico). Opus-FEC: el smoke R5 mostró que a 6 kbit/s CBR libopus no emite LBRR (salida `decode_fec` idéntica al PLC),
por lo que el brazo se declaró «sin FEC utilizable en estas condiciones» y no se generó.
