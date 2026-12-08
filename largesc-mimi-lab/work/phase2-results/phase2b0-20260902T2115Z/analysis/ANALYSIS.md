# Fase 2B-0 · análisis de la sonda

- Puerta 1 (equivalencia K constante): dentro de 1e-6 en todos: True; bit a bit: True; máx |Δ| 0.00e+00
- Localidad por frame de `decode_latent` (recorte temporal): 1/10 dentro de 1e-6; máx |Δ| 5.62e-03
- Schedule constante K=4 vía mezcla de latentes idéntico a `decode(codes_4)`: True
- Tokens K=8 idénticos a los de Fase 1: True
- Determinismo ASR (5 trabajos × 3 repeticiones): 5/5 idénticos

| Schedule | Método | n | LSD frontera (dB) | LSD interior | Exceso | Salto energía salida / ref (dB) | SI-SDR vs K8 | LSD en hueco | Propagación tras hueco (ms) | WER | Acc. intención (MInDS) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alt_8_2 | latent_mix | 10 | 8.149 | 7.412 | 0.737 | 4.151 / 4.000 | -2.8 | — | — | 0.764 | 0.833 |
| alt_8_2 | waveform_crossfade | 10 | 12.333 | 11.981 | 0.352 | 4.570 / 4.000 | -3.2 | — | — | 0.798 | 1.000 |
| const4 | latent_mix | 10 | — | 0.000 | — | — / — | -2.9 | — | — | 0.746 | 1.000 |
| fixed_k1 | decode | 10 | — | — | — | — / — | — | — | — | 0.966 | 0.000 |
| fixed_k2 | decode | 10 | — | — | — | — / — | — | — | — | 0.817 | 1.000 |
| fixed_k4 | decode | 10 | — | — | — | — / — | — | — | — | 0.746 | 1.000 |
| fixed_k8 | decode | 10 | — | — | — | — / — | — | — | — | 0.579 | 1.000 |
| half_2_8 | latent_mix | 10 | 4.440 | 3.782 | 0.658 | 2.149 / 1.581 | -5.0 | — | — | 0.769 | 0.833 |
| half_2_8 | waveform_crossfade | 10 | 9.248 | 4.983 | 4.265 | 2.751 / 1.581 | -4.5 | — | — | 0.766 | 0.833 |
| hole_mid | repeat_latent | 10 | 4.632 | 1.915 | 2.718 | 4.381 / 1.980 | 21.2 | 11.352 | 5202 | 0.626 | 1.000 |
| hole_mid | silence_latent | 10 | 8.303 | 1.905 | 6.398 | 12.484 / 1.980 | 23.0 | 34.211 | 5484 | 0.612 | 1.000 |
| hole_mid | wave_mute | 10 | 0.000 | 0.000 | 0.000 | 61.348 / 1.980 | 25.0 | 49.264 | 0 | 0.612 | 1.000 |
| hole_mid | wave_repeat_neighbor | 10 | 0.000 | 0.000 | 0.000 | 8.647 / 1.980 | 19.5 | 13.697 | 0 | 0.619 | 1.000 |
| hole_mid | zero_latent | 10 | 11.515 | 2.452 | 9.063 | 6.106 / 1.980 | 15.6 | 26.095 | 5694 | 0.612 | 1.000 |
| hole_start | repeat_latent | 10 | 16.950 | 5.337 | 11.612 | 3.890 / 2.657 | 25.3 | 21.811 | 12543 | 0.576 | 1.000 |
| hole_start | silence_latent | 10 | 16.950 | 5.337 | 11.612 | 3.890 / 2.657 | 25.3 | 21.811 | 12543 | 0.576 | 1.000 |
| hole_start | wave_mute | 10 | 0.000 | 0.000 | 0.000 | 40.345 / 2.657 | 49.2 | 33.241 | 0 | 0.589 | 1.000 |
| hole_start | wave_repeat_neighbor | 10 | 0.000 | 0.000 | 0.000 | 12.986 / 2.657 | 38.0 | 15.395 | 0 | 0.583 | 1.000 |
| hole_start | zero_latent | 10 | 12.309 | 6.314 | 5.995 | 10.341 / 2.657 | 19.3 | 38.150 | 12555 | 0.584 | 1.000 |

## Propagación tras el evento: LSD frente a K=8 (dB) por ventana posterior

| Schedule | Método | 0–0,25 s | 0,25–0,5 s | 0,5–1 s | 1–2 s | 2–4 s |
|---|---|---|---|---|---|---|
| hole_mid | repeat_latent | 6.252 | 5.038 | 4.973 | 4.862 | 4.980 |
| hole_mid | silence_latent | 7.351 | 5.369 | 4.964 | 4.889 | 5.035 |
| hole_mid | wave_mute | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hole_mid | wave_repeat_neighbor | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hole_mid | zero_latent | 9.151 | 5.896 | 5.872 | 5.458 | 5.369 |
| hole_start | repeat_latent | 9.244 | 7.015 | 6.427 | 5.906 | 5.670 |
| hole_start | silence_latent | 9.244 | 7.015 | 6.427 | 5.906 | 5.670 |
| hole_start | wave_mute | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hole_start | wave_repeat_neighbor | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hole_start | zero_latent | 9.644 | 8.151 | 7.556 | 7.144 | 6.572 |
| half_2_8 | latent_mix | 8.479 | 8.769 | 8.674 | 7.962 | 7.172 |
| half_2_8 | waveform_crossfade | 12.928 | 10.615 | 9.359 | 8.425 | 7.230 |
