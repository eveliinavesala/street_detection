"""Etsi vioittuneet kuvat Roihun TensorFlow-ympäristössä.

Käyttää samaa tf.io.decode_image-dekooderia kuin image_dataset_from_directory,
joten se tunnistaa myös kuvat, jotka Pillow hyväksyy mutta TensorFlow ei.
Vioittuneiden tiedostojen polut kirjoitetaan tiedostoon bad-images.txt.

Esimerkki ajosta:

    PYTHONPATH=src python -m street_detection.scripts.validate_images_tf \
        --data-root crops-v2 --output bad-images.txt --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("crops-v2"))
    parser.add_argument("--output", type=Path, default=Path("bad-images.txt"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=5000)
    return parser.parse_args()


def decode_image(path: Path) -> tuple[Path, str] | None:
    """Palauta polku ja virhe, jos TensorFlow ei pysty dekoodaamaan kuvaa."""
    try:
        raw = tf.io.read_file(str(path))
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        # Pakota dekoodauksen tuloksen materialisoituminen.
        _ = image.shape
    except Exception as exc:  # TensorFlow:n virheet + lukuvikojen varalta
        return path, repr(exc)
    return None


def main() -> None:
    args = parse_args()
    paths = sorted(args.data_root.rglob("*.jpg"))
    print(f"Tarkistetaan {len(paths)} kuvaa hakemistosta {args.data_root}", flush=True)

    bad_count = 0
    with args.output.open("w", encoding="utf-8") as output:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, result in enumerate(pool.map(decode_image, paths), start=1):
                if result is not None:
                    path, error = result
                    output.write(f"{path}\t{error}\n")
                    output.flush()
                    bad_count += 1
                    print(f"VIOITTUNUT: {path}", flush=True)
                if index % args.progress_every == 0 or index == len(paths):
                    print(
                        f"{index}/{len(paths)} tarkistettu; vioittuneita {bad_count}",
                        flush=True,
                    )

    print(f"Valmis. Vioittuneita: {bad_count}. Raportti: {args.output}", flush=True)
    if bad_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
