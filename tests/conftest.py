import random
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AA = "ACDEFGHIKLMNPQRSTVWY"


def make_sequences(n: int, length: int = 24, seed: int = 3) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(AA) for _ in range(length)) for _ in range(n)]


def write_conformer_npz(folder: Path, sequence: str, k: int = 3, seed: int = 0) -> Path:
    """A stand-in for one BioEmu job's output: batch_0.npz with `pos` (K, L, 3) CA coordinates and the `sequence`.
    The chain is a helix with per-conformer noise, so foldseek sees plausible geometry."""
    rng = np.random.default_rng(seed)
    n = len(sequence)
    t = np.arange(n)
    helix = np.stack([2.3 * np.cos(np.deg2rad(100) * t), 2.3 * np.sin(np.deg2rad(100) * t), 1.5 * t], axis=1)
    pos = np.stack([helix + rng.normal(0, 0.35, helix.shape) for _ in range(k)]).astype(np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "batch_0.npz"
    np.savez(path, pos=pos, sequence=np.array(sequence))
    return path


def make_ppi_fixture(tmp: Path, rows: int = 12, k: int = 3) -> tuple[Path, Path]:
    """(csv, conformer zip): `rows` protein pairs over 8 unique sequences, binary label, one BioEmu-style folder per sequence."""
    seqs = make_sequences(8)
    rng = random.Random(5)
    lines = ["pair,protein_a,protein_b,interacts"]
    for i in range(rows):
        a, b = rng.sample(seqs, 2)
        lines.append(f"p{i},{a},{b},{i % 2}")
    csv_path = tmp / "pairs.csv"
    csv_path.write_text("\n".join(lines) + "\n")
    src = tmp / "bioemu_src"
    for i, s in enumerate(seqs):
        write_conformer_npz(src / f"job_{i}", s, k=k, seed=i)
    zip_path = tmp / "conformers.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(src.rglob("*.npz")):
            zf.write(f, f.relative_to(src).as_posix())
    return csv_path, zip_path


def make_property_fixture(tmp: Path, rows: int = 12, k: int = 3, regression: bool = True) -> tuple[Path, Path]:
    seqs = make_sequences(rows, seed=9)
    rng = random.Random(11)
    lines = ["name,sequence,value"]
    for i, s in enumerate(seqs):
        value = round(sum(c in "AVILMFWC" for c in s) / len(s) + rng.gauss(0, 0.02), 4) if regression else i % 2
        lines.append(f"s{i},{s},{value}")
    csv_path = tmp / "props.csv"
    csv_path.write_text("\n".join(lines) + "\n")
    src = tmp / "bioemu_src"
    for i, s in enumerate(seqs):
        write_conformer_npz(src / f"job_{i}", s, k=k, seed=100 + i)
    zip_path = tmp / "conformers.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in sorted(src.rglob("*.npz")):
            zf.write(f, f.relative_to(src).as_posix())
    return csv_path, zip_path
