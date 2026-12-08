from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import edge_tts


VOICE = "es-ES-ElviraNeural"


async def generate(manifest_path: Path) -> None:
    root = manifest_path.parent.parent
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for case in payload["cases"]:
        target = root / case["synthetic_audio"]
        target.parent.mkdir(parents=True, exist_ok=True)
        mp3 = target.with_suffix(".mp3")
        await edge_tts.Communicate(case["transcript"], VOICE).save(str(mp3))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ac", "1", "-ar", "24000", str(target)],
            check=True,
        )
        mp3.unlink(missing_ok=True)
        print(f"Generado {target}")
    payload["synthetic_voice"] = {
        "engine": "Microsoft Edge TTS",
        "voice": VOICE,
        "voice_origin": "synthetic",
        "consent_recorded": True,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(generate(Path(__file__).resolve().parent.parent / "corpus" / "reuse-pilot-manifest.json"))
