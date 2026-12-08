# Atribución de datos · Fase 1

Los dos corpus son públicos y se distribuyen bajo Creative Commons Attribution 4.0 (CC BY 4.0).
Este directorio conserva una selección determinista de audios, su versión canónica remuestreada
y transformaciones derivadas (reconstrucciones MIMI y Opus). Las modificaciones se declaran abajo.

## fleurs

- Repositorio: https://huggingface.co/datasets/google/fleurs (`google/fleurs`)
- Revisión fijada: `437d9e667fa3a2a08a1957f810bf2c3b5050d221`
- Configuración/split: `es_419` / `validation`; shard `es_419/validation-00000-of-00001.parquet`
- SHA-256 del shard descargado: `4318ab0fdf28bc413a209b77afc19b1d0b466e9166e5852b217de5fe94225f1c` (Hub LFS: `4318ab0fdf28bc413a209b77afc19b1d0b466e9166e5852b217de5fe94225f1c`)
- Licencia: CC-BY-4.0 — https://creativecommons.org/licenses/by/4.0/
- Cita: Conneau et al. (2022). FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. https://arxiv.org/abs/2205.12446
- Referencia textual: human_transcription
- Modificaciones: selección determinista de una submuestra; conversión a mono WAV PCM16 a 24 kHz (remuestreo soxr/scipy, sin denoise ni normalización de sonoridad); reconstrucciones con códecs MIMI y Opus.

## minds14

- Repositorio: https://huggingface.co/datasets/PolyAI/minds14 (`PolyAI/minds14`)
- Revisión fijada: `40ce77cb32a384e4d50a568e1ec39ac804019d33`
- Configuración/split: `es-ES` / `train`; shard `es-ES/train-00000-of-00001.parquet`
- SHA-256 del shard descargado: `989bf2f90676a5eb5852fe785a03b1d9b97763e0febbd0fd0a3f489afd83badf` (Hub LFS: `989bf2f90676a5eb5852fe785a03b1d9b97763e0febbd0fd0a3f489afd83badf`)
- Licencia: CC-BY-4.0 — https://creativecommons.org/licenses/by/4.0/
- Cita: Gerz et al. (2021). Multilingual and Cross-Lingual Intent Detection from Spoken Data. EMNLP. https://aclanthology.org/2021.emnlp-main.591/
- Referencia textual: dataset_transcription_google_asr_1best. Según el artículo de MInDS-14, las transcripciones se obtuvieron con Google ASR (1-best); no son transcripciones humanas. Las etiquetas de intención sí son de referencia (tarea asignada al hablante).
- Modificaciones: selección determinista de una submuestra; conversión a mono WAV PCM16 a 24 kHz (remuestreo soxr/scipy, sin denoise ni normalización de sonoridad); reconstrucciones con códecs MIMI y Opus.

Ningún audio privado del usuario forma parte de este corpus.
