# Resultados Fase 0-D · run `phase0d-20260901T2015Z`

Informe principal: `work/claude-runs/phase0-d-vm-validation.md`. Estado: **COMPLETADA**.

| Directorio | Contenido |
|---|---|
| `vm-artifacts/vm/` | Inventario sanitizado de la VM, `env.json`, `pip-freeze.txt`, `nvidia-smi.txt`, fuente de la API de moshi 0.2.13, advertencia de sombreado |
| `vm-artifacts/tests/tests-vm.txt` | pytest en el venv MIMI real (34 passed) |
| `vm-artifacts/preflight.json` | Preflight offline (`local_files_only`, `HF_HUB_OFFLINE=1`) + control negativo |
| `vm-artifacts/smoke/run-{A,B,C}/` | Smoke MIMI independiente ×3 (`report.json`, `input.wav`, `mimi.wav`, `tokens.npy`, `SHA256SUMS`) |
| `vm-artifacts/probe/run-P2/` | Sonda de jerarquía/reducción de codebooks, referencia 8 (principal), con WAV y control negativo |
| `vm-artifacts/probe/run-P1/` | Sonda con referencia 32 (complementaria; WAV en la VM) |
| `vm-artifacts/verification/` | `verification.json` (gates + diagnósticos + repetibilidad) |
| `vm-artifacts/speech/run-S2/` | Matriz de escucha exploratoria K=1,2,4,8 sobre 4 audios autorizados (referencia 8); WAV descargados solo para `s01` y `s03` |
| `vm-artifacts/speech/run-S1/` | Ídem con referencia 32 (complementaria; WAV idénticos a S2, en la VM) |
| `vm-artifacts/logs/`, `vm-artifacts/driver/` | Salidas y scripts remotos tal como se ejecutaron |
| `driver/`, `logs/` | Driver SSM local (`ssm-lib.sh`, `remote-*.sh`) y salidas SSM |
| `baseline/mimi-clean-smoke.v1.py` | Smoke original (rollback) |
| `speech/manifest-input.json` | Manifiesto de entrada (rutas de la VM; los audios no se copian aquí) |
| `upload-manifest.sha256` | Hashes de los archivos subidos a la VM |
| `SHA256SUMS.local` | Hashes de todo este directorio |

Audio privado-derivado (reconstrucciones de habla autorizada) solo en almacenamiento privado; no publicar. Nada de este directorio constituye evidencia de comunicación semántica.
