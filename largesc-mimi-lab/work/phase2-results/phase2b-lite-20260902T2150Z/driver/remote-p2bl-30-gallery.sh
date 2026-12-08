#!/usr/bin/env bash
# Fase 2B-Lite · empaqueta solo los WAV de la galería (24 archivos públicos) y los sube a S3.
set -e
BUCKET=largesc-lab-154281998833-20260812
G=/root/voiceexp-phase2/export/$RUN_ID-gallery.tgz
cd "$R"
tar czf "$G" -T - <<LIST
variants/fleurs-01520/ge10__s1__k2.wav
variants/fleurs-01520/ge10__s1__k4.wav
variants/fleurs-01520/ge10__s1__k8.wav
variants/fleurs-01520/ge10__s1__k8wp.wav
variants/fleurs-01520/ge10__s1__opus_24k.wav
variants/fleurs-01520/ge10__s1__opus_6k.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__k2.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__k4.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__k8.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__k8wp.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__opus_24k.wav
variants/minds-60265f0ecfa37e1cf217af3e/ge10__s1__opus_6k.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__k2.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__k4.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__k8.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__k8wp.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__opus_24k.wav
variants/minds-60266337c7abb7f83213826c/ge10__s1__opus_6k.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__k2.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__k4.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__k8.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__k8wp.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__opus_24k.wav
variants/minds-6026662fdc3604f481bcb564/ge10__s1__opus_6k.wav
LIST
sha256sum "$G" | tee "$G.sha256"
tar tzf "$G" | wc -l
aws s3 cp "$G" "s3://$BUCKET/listen/$RUN_ID/$(basename "$G")" --only-show-errors && aws s3 cp "$G.sha256" "s3://$BUCKET/listen/$RUN_ID/$(basename "$G").sha256" --only-show-errors && echo uploaded
