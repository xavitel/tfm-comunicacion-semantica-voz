# Resultados Fase 2B-0 · run `phase2b0-20260902T2115Z`

Sonda de viabilidad de decodificación MIMI con K variable en el tiempo mezclando latentes cuantizados. Informe:
`work/claude-runs/phase2b0-variable-k-decoding-probe.md`. Solo datos públicos (MInDS-14/FLEURS de la Fase 1, CC BY 4.0).

| Ruta | Contenido |
|---|---|
| `run/probe/probe_report.json` | Puertas por audio: equivalencia K constante (bit a bit), localidad de `decode_latent`, schedules y métricas por método; configuración, modelo, latente de silencio. |
| `run/probe/<sample_id>/` | WAV: `k1..k8.wav` (decodificados de referencia) y `<schedule>__<método>.wav` (mezcla de latentes, ocultaciones, crossfade de forma de onda). |
| `run/asr/probe.jsonl`, `run/asr/probe_spot3.jsonl` | ASR (1 repetición) de los 190 WAV y comprobación de determinismo (5 trabajos × 3). |
| `analysis/` | `ANALYSIS.md`, `analysis.json`, `gate1_equivalence.csv`, `decode_latent_locality.csv`, `schedule_methods.csv`, `propagation_after_event.csv`. |
| `driver/`, `logs/` | Driver SSM y salidas. |
| `s3-download/` | Tarball descargado de `listen/phase2b0-20260902T2115Z/` con hash verificado. |
| `SHA256SUMS` | Hashes del directorio. |

Para escuchar: `run/probe/<sample_id>/half_2_8__latent_mix.wav` frente a `half_2_8__waveform_crossfade.wav` (transición K=2→8 en la mitad), y `hole_mid__repeat_latent.wav` frente a `hole_mid__wave_repeat_neighbor.wav` y `hole_mid__wave_mute.wav` (hueco de 0,4 s en el centro).
