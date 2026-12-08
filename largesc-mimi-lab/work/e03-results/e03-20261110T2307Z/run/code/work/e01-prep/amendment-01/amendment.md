# E01 · Anexo 01 · Segundo receptor ASR (e01-fleurs-es419-test-v1-amendment-01)

Congelado el 2026-10-14T22:16:39Z, antes de ejecutar E01 (no existe ningún run) y antes de transcribir audio de test con el segundo receptor. Lo aprobó Javier Espejo Garrido el 14/10/2026, incluida la elección del modelo. El texto normativo es `amendment.json`; este resumen no lo sustituye. Protocolo padre: `../protocol.json` (`2de8f15f55b8…`), que no cambia.

- **Finalidad:** el capítulo de método reconoce como amenaza a la validez que la sensibilidad con Whisper large-v3 no es una réplica independiente (turbo es large-v3 podado). El anexo añade un receptor de otra familia (codificador autosupervisado + CTC, sin decodificador autorregresivo ni modelo de lenguaje) para comprobar si el signo y el intervalo de los contrastes de E01 se mantienen.
- **Alcance:** no cambia nada del protocolo principal. H1, Holm, veredicto, puertas y brazos siguen siendo los de `protocol.json`, juzgados con Whisper. El anexo es secundario y descriptivo: no hay Holm ni veredicto con el segundo receptor, y su WER absoluta no se compara con la de Whisper.
- **Receptor:** `jonatasgrosman/wav2vec2-xls-r-1b-spanish`, revisión `c5a0ece512e3402ce25690ef70d6df66b8fd1ba3`, Apache-2.0. Preentrenamiento XLS-R 1B (VoxPopuli, MLS, Common Voice, VoxLingua107, BABEL). Ajuste en español con train y validation de Common Voice 8.0, MediaSpeech, Multilingual TEDx, MLS y VoxPopuli. `pytorch_model.bin` (3 850 517 681 B, oid LFS `8ebf5dc11c60b16d…`) se subió el 3/2/2022, antes de la publicación de FLEURS (arXiv 2205.12446, 25/5/2022), así que no pudo ver FLEURS. WER voraz declarada en la ficha: 9,97 en Common Voice 8.0 test y 24,79 en Robust Speech Event dev.
- **Por qué este modelo:** las alternativas modernas evaluadas (Parakeet-TDT-0.6B-v3 y Canary-1B-v2, MMS-1b-all, OWSM v3.1/v4) se entrenaron con FLEURS, lo que comprometería la independencia sobre FLEURS test. Frente a wav2vec2-large-xlsr-53-spanish, propuesto al principio y sustituido antes de congelar, el 1B tiene más datos de ajuste y mejor WER en el mismo dev (24,79 frente a 30,19). Al no usar modelo de lenguaje, mide lo que conserva la señal sin el prior lingüístico de Whisper.
- **Decodificación y preprocesado:** CTC voraz (argmax por trama), sin el modelo de lenguaje del repositorio (ni pyctcdecode ni kenlm). Audio mono, remuestreado a 16 kHz con soxr VHQ, normalización del `Wav2Vec2FeatureExtractor` de la revisión fijada, un audio por lote sin padding, `torch.no_grad()`, fp32 estricto (TF32 desactivado), atención `eager` y cuDNN determinista sin benchmark. Se fijan revisión, tamaño y SHA-256 de los seis ficheros del modelo. La descarga y la transcripción se niegan si no coinciden.
- **Brazos transcritos:** limpios `original`, `K8_clean` y `O6_clean`. Con pérdidas, F8, R8, U8 y O6 en iid05, iid10, ge05 y ge10, con las semillas 101–103. Quedan fuera T1P, K2 y K4. Los trabajos salen de filtrar `asr/jobs_main.jsonl` de E01 (mismo job_id y mismos WAV), 51 por audio. La muestra de determinismo son 24 trabajos (`stable_key(20261011, 'e01a1-spot', job_id)`) con 3 repeticiones.
- **Métricas:** WER (y CER) por audio con la misma normalización `phase1-es-v1` y la misma referencia que E01.
- **Puertas:**
  - Mismo run que evaluó E01: protocolo, máscaras y `asr/main.jsonl` iguales, con `eval/` principal presente. Es bloqueante: si no se cumple, no se calcula nada.
  - Cobertura completa: un trabajo que falte invalida su brazo.
  - Determinismo de la muestra: si falla, se invalidan todos los brazos del receptor.
  - Identidad del receptor.
  - Aptitud, fijada a priori: si la WER media del original limpio supera 0,30, el receptor no es apto para este corpus. En ese caso, agregados y contrastes se informan como descriptivos y sin clasificación de concordancia.
- **Contrastes (a − b en WER):** U8−R8, F8−R8, F8−O6 y R8−O6 en las cuatro condiciones. Diferencia por audio promediando las tres semillas y bootstrap por audio de 2000 réplicas con el generador `stable_key(20261012, 'e01a1', cond, a, b)`. Se dan IC percentil 95 % y p bilateral del bootstrap, sin Holm.
- **Concordancia con Whisper** (por contraste y condición, a partir de `eval/contrasts.json`):
  - `concordante`: ambos IC excluyen 0 con el mismo signo.
  - `discordante`: ambos lo excluyen con signo opuesto.
  - `solo_whisper` o `solo_wav2vec2`: solo uno de los dos lo excluye.
  - `ambos_inconclusos`: ninguno lo excluye.
  - `no_valido`: algún brazo está invalidado en E01 o en el anexo.
  - `sin_clasificar`: el receptor no es apto.
- **Precomprobación (14/10/2026, CPU local, audio de desarrollo):**
  - Se verificó la descarga, y los pesos cargaron completos.
  - Las repeticiones dieron textos idénticos entre procesos.
  - La WER de los originales de 3 audios FLEURS validation fue 0,290, 0,056 y 0,000 (media 0,115). La primera se debe sobre todo a que el modelo escribe los números con palabras y la referencia los da en cifras.
  - No informa ni ajusta el umbral.
- **Coste estimado:** ≈ 350 × (3 + 4 × 3 × 4) = 17 850 transcripciones, más 72 de la muestra. Del orden de 1 h adicional de VM L4 o menos (≈ 1 USD). Es una estimación, no una medida.
- **Ejecución:** la lanza Javier en la VM del E01 siguiendo `RUNBOOK.md` de este directorio.
  - A0–A1 (entorno y modelo): tras el paso 0 principal.
  - A2–A3 (trabajos y ASR): después de las dos órdenes ASR del paso 8 y antes de sus líneas `SHA256SUMS` y `tar`.
  - A4 (`scripts/e01a1-evaluate.py`): en local, una sola vez, después del paso 9.

  Ningún encargo de redacción arranca recursos de pago.
