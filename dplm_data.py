"""Shared utilities for DynamicsPLM finetune + inference.

Ported from tamarind-utils run_scripts/dynamicsplm_utils.py @ 902329d6fde8543587ff656785029af3b68cfbf8. Changes:
  * paths come from the environment (DPLM_BASE_DIR, FOLDSEEK_BIN, BIOEMU_PYTHON) with the Dockerfile's locations
    as defaults; the SaProt vocabulary is read on first use, not at import;
  * BioEmu runs through the interpreter of its own virtualenv instead of `conda run -n bioemu`, and keeps its
    embeddings cache in the job's work folder instead of /opt;
  * `emit_training_yaml` takes the output folder as an argument;
  * removed: the checkpoint/resume overlay of training.py and the subprocess launcher (the trainer now runs in
    this process, see dplm_run.py), and the run-time edit of lmdb_dataset.py (applied in the vendored file).


Pipeline (matches upstream DynamicsPLM main.py:535-630):
  (1) BioEmu conformer pre-pass — runs under the `bioemu` conda env to generate
      K NPZ files per unique sequence (each NPZ has 'pos' + 'sequence' keys).
      Subprocesses out because bioemu's deps (TF/JAX/torch 2.12+cu13) conflict
      with the dynamicsplm env's pinned torch 1.13.1+cu116.
  (2) NPZ → CA-only PDB conversion (this env).
  (3) Foldseek tokenization on each PDB → 3Di token string.
  (4) Aggregate K token strings → per-residue (L, K) SHP histogram.
  (5) Pad/trim to (L, TARGET_K) + normalize.
  (6) Write per-row LMDB with `shp` keys for the upstream training pipeline.

Vendored from upstream main.py (with light cleanup): _AA1TO3_FALLBACK,
_aa1_to_aa3_array, _coerce_sequence_to_1letter, _format_atom_line, _write_pdb,
npz_to_pdb, foldseek_tokens_for_pdb, tokens_to_distribution,
tokens_to_head_weights, THREEDI_ALPHABET, TARGET_K.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

DYNAMICSPLM_DIR = os.environ.get("DYNAMICSPLM_DIR") or str(Path(__file__).resolve().parent / "dynamicsplm")
SAPROT_WEIGHTS_PATH = os.environ.get("DPLM_BASE_DIR", "/opt/dynamicsplm/SaProt_650M_AF2")
FOLDSEEK_BIN = os.environ.get("FOLDSEEK_BIN", "/opt/foldseek/bin/foldseek")
BIOEMU_PYTHON = os.environ.get("BIOEMU_PYTHON", "/opt/bioemu-env/bin/python")
BIOEMU_NUM_SAMPLES_DEFAULT = 10
TARGET_K = 20  # matches upstream main.py:532


# ────────────────────────────────────────────────────────────────────────────────
# Vendored helpers (npz → pdb)
# ────────────────────────────────────────────────────────────────────────────────

_AA1TO3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    "X": "GLY", "U": "SEC", "O": "PYL",
}

def _load_struct_vocab(vocab_path: str) -> list[str]:
    """Mirror upstream `SHPEmbeddingLayer.__init__` (base.py:42-49): walk the SaProt
    vocab in file order, collect each unique struct_tok (the second char of the
    two-char SaProt tokens), skipping the masked `#` entries. The order of the
    resulting list is what upstream uses as struct_vocab_map, so our SHP
    tensor's column j corresponds to struct_vocab[j] — matching the j-th
    column of `self.full_embed` that gets multiplied in `(struct_embeds * shp_vals).sum(dim=1)`.
    """
    struct_vocab: list[str] = []
    with open(vocab_path) as f:
        for line in f:
            tok = line.strip()
            if len(tok) != 2:
                continue
            struct_tok = tok[1]
            if struct_tok == "#":
                continue
            if struct_tok not in struct_vocab:
                struct_vocab.append(struct_tok)
    return struct_vocab


_VOCAB_CACHE: dict[str, list[str]] = {}


def struct_vocab() -> list[str]:
    """The SaProt structure alphabet (20 letters for SaProt_650M_AF2 and 35M), read on first use."""
    path = f"{SAPROT_WEIGHTS_PATH}/vocab.txt"
    if path not in _VOCAB_CACHE:
        _VOCAB_CACHE[path] = _load_struct_vocab(path)
    return _VOCAB_CACHE[path]


def struct_index() -> dict[str, int]:
    return {c: i for i, c in enumerate(struct_vocab())}


def _aa1_to_aa3(seq: str) -> list[str]:
    return [_AA1TO3.get(c.upper(), "GLY") for c in seq]


def _coerce_sequence_to_1letter(seq_obj) -> str:
    if isinstance(seq_obj, str):
        return seq_obj
    if isinstance(seq_obj, (bytes, bytearray)):
        return bytes(seq_obj).decode("utf-8")
    if isinstance(seq_obj, (list, tuple)):
        if len(seq_obj) == 1 and isinstance(seq_obj[0], str):
            return seq_obj[0]
        return "".join(str(x) for x in seq_obj)
    arr = np.asarray(seq_obj)
    arr = arr.squeeze()
    if arr.shape == ():
        return str(arr.item())
    return "".join(str(x) for x in arr.tolist())


def _format_atom_line(serial, res3, chain_id, resseq, x, y, z, occ=1.0, b=0.0, element="C"):
    return (
        f"ATOM  {serial:5d}  CA  {res3:>3s} {chain_id}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}          {element:>2s}\n"
    )


def _write_pdb(out_pdb: Path, coords_models, res3, chain_id="A"):
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pdb, "w", encoding="utf-8", newline="\n") as f:
        atom_serial = 1
        for m_idx, coords in enumerate(coords_models):
            if len(coords_models) > 1:
                f.write(f"MODEL     {m_idx + 1:4d}\n")
            coords = np.where(np.isfinite(coords), coords, 0.0)
            for i in range(coords.shape[0]):
                x, y, z = coords[i]
                f.write(_format_atom_line(atom_serial, res3[i], chain_id, 1 + i, x, y, z))
                atom_serial += 1
            if len(coords_models) > 1:
                f.write("ENDMDL\n")
        f.write("END\n")


def npz_to_pdb(npz_path: Path, out_pdb_stem: Path, chain_id="A") -> list[Path]:
    """Expand a BioEmu NPZ shard into one PDB per conformer sample.

    `pos` may be shape (L, 3) for a single sample or (K, L, 3) for a batch.
    Writes single-MODEL PDBs (no MODEL/ENDMDL wrappers) — multi-MODEL PDBs
    silently drop all-but-MODEL-1 in upstream's foldseek_util.get_struc_seq
    because it short-circuits at `if chain not in seq_dict` on the first
    record. Splitting up front means foldseek sees one structure per file
    and emits one token string per file, which is what tokens_to_head_weights
    needs to build a real per-residue 3Di histogram over K samples.

    Returns the list of PDB paths written; empty if the NPZ is malformed.
    """
    # allow_pickle=False: NPZ is attacker-controllable (conformerFiles); pickle = RCE.
    data = np.load(npz_path, allow_pickle=False)
    if "pos" not in data or "sequence" not in data:
        return []
    pos = np.asarray(data["pos"])
    seq = _coerce_sequence_to_1letter(data["sequence"])
    L = len(seq)
    if pos.ndim == 2:
        if pos.shape != (L, 3):
            return []
        coords_per_sample = [pos]
    elif pos.ndim == 3:
        K, Lp, D = pos.shape
        if (Lp, D) != (L, 3):
            return []
        coords_per_sample = [pos[k] for k in range(K)]
    else:
        return []
    res3 = _aa1_to_aa3(seq)
    written: list[Path] = []
    for k, coords in enumerate(coords_per_sample):
        out_pdb = out_pdb_stem.with_name(f"{out_pdb_stem.stem}_{k}.pdb")
        _write_pdb(out_pdb, [coords], res3, chain_id=chain_id)
        written.append(out_pdb)
    return written


def foldseek_tokens_for_pdb(pdb_path: str, chain: str = "A") -> str:
    """Get 3Di token string for a PDB chain via upstream's foldseek_util.

    Foldseek emits 3Di tokens as UPPERCASE letters, but SaProt's vocab encodes
    the struct-token half of each two-char vocab entry as LOWERCASE (e.g. `Ap`,
    `Ay`, ...). Upstream's `get_struc_seq` already case-folds when constructing
    `combined_seq` (foldseek_util.py:85) but the raw `struc_seq` it returns at
    row[1] stays uppercase. Lowercase here so callers can lookup against
    STRUCT_INDEX directly.
    """
    sys.path.insert(0, DYNAMICSPLM_DIR)
    from utils.foldseek_util import get_struc_seq  # noqa: WPS433
    parsed = get_struc_seq(FOLDSEEK_BIN, pdb_path, [chain], plddt_mask=False)
    if chain not in parsed:
        raise KeyError(f"Chain {chain} not found in {pdb_path}")
    row = parsed[chain]
    return row[1].lower()


def tokens_to_head_weights(token_strs: list[str], eps: float = 1e-3) -> np.ndarray:
    """Per-residue 3Di-token histogram → (L, NUM_STRUCT_TOKENS) SHP logits.

    Column j corresponds to struct_vocab[j]: the LOGIT of P(residue i's 3Di token ==
    struct_vocab[j]) across K=len(token_strs) BioEmu samples. The model reads this as
    `shp_logits` and applies softmax (dynamic_plm_ppi_model.py:60) to recover the
    empirical distribution, then `(struct_embeds * shp_vals).sum(dim=1)` in
    SHPEmbeddingLayer.forward weights each struct-token embedding by it.

    Storing logits rather than probabilities so softmax(logits) == probs.
    If we stored probs, softmax would re-flatten them.

    STRUCT_INDEX is keyed by lowercase chars matching SaProt's vocab struct_vocab_map
    ordering; foldseek_tokens_for_pdb() lowercases the upstream foldseek output.
    """
    L = len(token_strs[0])
    index = struct_index()
    num_struct_tokens = len(index)
    counts = np.zeros((L, num_struct_tokens), dtype=np.int32)
    for s in token_strs:
        for i, c in enumerate(s):
            j = index.get(c)
            if j is not None:
                counts[i, j] += 1
    probs = (counts + eps) / (counts.sum(axis=1, keepdims=True) + eps * num_struct_tokens)
    return np.log(probs).astype(np.float16)


def consensus_3di_from_token_strs(token_strs: list[str]) -> str:
    """Per-residue consensus (modal) 3Di token across the K BioEmu frames.

    This is the static structural half SaProt needs: paired with the raw AA it forms the
    combined <AA><3Di> token string the upstream dataset tokenizes. Without it the writers
    store raw AA, SaProt's structure-aware tokenizer collapses each residue to a single
    <unk>, and the SHP fusion in base.py never fires (every position is identity-blind).

    Length == len(token_strs[0]); chars are lowercase to match SaProt's vocab (foldseek
    output is lowercased upstream in foldseek_tokens_for_pdb). Ties broken by lowest
    struct-vocab index for determinism; a position with no recognized 3Di keeps frame 0's
    char (foldseek's own emission for that residue)."""
    L = len(token_strs[0])
    index = struct_index()
    out = []
    for i in range(L):
        counts: dict[str, int] = {}
        for s in token_strs:
            c = s[i]
            if c in index:
                counts[c] = counts.get(c, 0) + 1
        if counts:
            out.append(max(counts, key=lambda c: (counts[c], -index[c])))
        else:
            out.append(token_strs[0][i])
    return "".join(out)


def _normalize_frame_lengths(token_strs: list[str]) -> list[str]:
    """Keep only frames whose length matches the modal frame length.

    Restores the per-frame length-consistency guard upstream had (main.py asserted all
    frames equal-length). A degenerate conformer can make foldseek emit a different-length
    3Di string for one frame; dropping it (vs an IndexError in the histogram loop, or a
    silent per-residue undercount) keeps the histogram + consensus well-defined."""
    if not token_strs:
        return token_strs
    from collections import Counter
    modal_len = Counter(len(s) for s in token_strs).most_common(1)[0][0]
    kept = [s for s in token_strs if len(s) == modal_len]
    if len(kept) != len(token_strs):
        print(f"[shp] dropped {len(token_strs) - len(kept)} conformer frame(s) with "
              f"inconsistent 3Di length (modal={modal_len})", flush=True)
    return kept


def _make_shp_entry(seq: str, hist: np.ndarray, three_di: str) -> dict:
    """Package one sequence's SHP histogram + combined <AA><3Di> SaProt input.

    Both are aligned to len(seq) and co-indexed per residue, so base.py's
    shp_tensor[offset] lines up with input_ids[j] (offset = j-1, past the CLS token).
    The combined string is what the LMDB writers store as the seq field; raw AA would
    tokenize to a single <unk> and the SHP fusion would never fire.

    Alignment is defensive — foldseek runs on a PDB with exactly len(seq) residues, so
    len(three_di) == len(seq) by construction; the trim/pad only guards a foldseek
    residue-count divergence."""
    L = len(seq)
    cur = len(three_di)
    if cur > L:
        hist = hist[:L]
        three_di = three_di[:L]
    elif cur < L:
        pad = L - cur
        last_row = hist[-1:] if cur else np.zeros((1, hist.shape[1]), dtype=hist.dtype)
        hist = np.concatenate([hist, np.repeat(last_row, pad, axis=0)], axis=0)
        three_di = three_di + (three_di[-1] if three_di else "a") * pad
    combined = "".join(a + d for a, d in zip(seq.upper(), three_di))
    return {"shp": hist.tolist(), "combined": combined}


# ────────────────────────────────────────────────────────────────────────────────
# BioEmu pre-pass
# ────────────────────────────────────────────────────────────────────────────────


def _run_bioemu_subprocess(
    sequence: str,
    num_samples: int,
    out_dir: Path,
    msa_file: Path | None = None,
) -> None:
    """Shell out to the bioemu environment to generate NPZ samples for one sequence.

    The bioemu env has its own heavy stack (jax + torch 2.x) that doesn't fit
    in our pinned dynamicsplm env. Subprocess returns when sampling is done.

    BioEmu's own stack (jax, torch 2.6) lives in a separate virtualenv (BIOEMU_PYTHON); its output streams straight
    through (the built-in used `conda run --no-capture-output` for the same reason).

    If `msa_file` is provided, pass it as bioemu's `sequence` arg — bioemu
    detects the `.a3m` extension and reads the MSA from disk instead of
    calling the rate-limited ColabFold API. Customers precompute MSAs via
    the standalone MSA tool and upload them through the dynamicsplm settings.

    The Dockerfile pins tensorflow-cpu==2.16.2 in the bioemu env — newer
    tensorflow-cpu (≥2.21) double-registers xla/xla_data.proto via libprotobuf
    and aborts on any `import tensorflow`. If a future bioemu pulls TF back
    in unpinned, watch for status 134 aborts after sampling.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_arg = str(msa_file) if msa_file else sequence
    # BioEmu default batch_size_100=10 computes batch_size as int(10*(100/L)^2)
    # which floors to 0 for L>~316 -> range() crash. Scale so batch_size >=1.
    L = len(sequence)
    batch_size_100 = max(10, math.ceil((L / 100) ** 2) + 1)
    # cache_so3_dir + cache_embeds_dir skip the sequence-independent igso3 +
    # sequence-dependent AF2-embedding recomputation across samples within a
    # run. Dockerfile pre-bakes the so3 cache so even sample 1 of a fresh pod
    # gets the lookup for free (~2-3 min saved per sample).
    # The embeddings are this job's data: kept in the job's work folder (the image's /opt is not writable at run time).
    embeds_dir = os.environ.get("BIOEMU_EMBEDS_DIR") or str(out_dir.parent / "bioemu_embeds")
    so3_dir = os.environ.get("BIOEMU_SO3_DIR", "/opt/bioemu_cache/so3")
    runner = f"""
import os, sys
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"  # jax BFC prealloc hangs colabfold AF2 load under Modal gVisor
from bioemu.sample import main as sample
sample(
    sequence={seq_arg!r},
    num_samples={num_samples},
    batch_size_100={batch_size_100},
    output_dir={str(out_dir)!r},
    cache_so3_dir={so3_dir!r},
    cache_embeds_dir={embeds_dir!r},
    filter_samples=False,  # bioemu 1.1.0 drops all conformers for long proteins → crash; we read raw NPZ, never samples.xtc
)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
"""
    script_path = out_dir / "_runner.py"
    script_path.write_text(runner)
    # BioEmu looks for the AlphaFold2 parameters under ~/.cache/colabfold; the image bakes them under BIOEMU_HOME so the
    # lookup does not depend on which user or home directory the run has.
    env = {**os.environ, "HOME": os.environ.get("BIOEMU_HOME", "/opt/bioemu-home")}
    subprocess.check_call([BIOEMU_PYTHON, str(script_path)], env=env)


def _sequence_to_shp_tensor(
    sequence: str,
    num_samples: int,
    work_dir: Path,
    msa_file: Path | None = None,
) -> dict | None:
    """End-to-end: sequence → K conformers via BioEmu → PDB frames → SHP entry.

    Returns {"shp": (L,20) histogram, "combined": <AA><3Di> SaProt string} or None if any
    step fails (caller can write the entry without it). The combined string is the static
    structural input SaProt needs; the histogram is the dynamics enrichment on top.
    """
    npz_dir = work_dir / "npz"
    pdb_dir = work_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)

    # 1. BioEmu generates K NPZ shards (writes batch_*.npz into npz_dir).
    _run_bioemu_subprocess(sequence, num_samples, npz_dir, msa_file=msa_file)

    # 2. NPZ → CA-only PDB (one per conformer sample). BioEmu's `pos` may be
    # batched (K, L, 3), and foldseek_util drops all but MODEL 1, so we split
    # eagerly to keep every sample's signal.
    pdb_frames: list[Path] = []
    for npz_path in sorted(npz_dir.glob("batch_*.npz")):
        out_stem = pdb_dir / npz_path.stem
        pdb_frames.extend(npz_to_pdb(npz_path, out_stem))
    if not pdb_frames:
        print(f"[bioemu] No valid PDB frames after NPZ conversion for {sequence[:20]}…")
        return None

    # 3. Foldseek per frame → 3Di token strings.
    token_strs = []
    for pdb_file in pdb_frames:
        try:
            tokens = foldseek_tokens_for_pdb(str(pdb_file))
            token_strs.append(tokens)
        except Exception as e:
            print(f"[bioemu] Foldseek failed on {pdb_file.name}: {e}")
            continue
    token_strs = _normalize_frame_lengths(token_strs)
    if not token_strs:
        return None

    # 4. Aggregate per-residue 3Di token distribution across K samples into (L, 20) and
    # the per-residue consensus 3Di. Column j of the histogram is P(struct_vocab[j] at
    # residue i) — matches SHPEmbeddingLayer's column ordering so (struct_embeds *
    # shp_vals).sum(dim=1) weights each struct-token embedding correctly; the consensus
    # 3Di pairs with the AA to form the combined <AA><3Di> SaProt input.
    return _make_shp_entry(sequence, tokens_to_head_weights(token_strs),
                           consensus_3di_from_token_strs(token_strs))


def _shp_tensor_from_npz_dir(sequence: str, conf_dir: Path, work_dir: Path,
                             num_samples: int | None = None) -> dict | None:
    """Precomputed-conformer analogue of _sequence_to_shp_tensor: skip BioEmu and
    read a standalone bioemu job's existing batch_*.npz, running the same
    npz_to_pdb → foldseek → histogram + consensus-3Di chain (the standalone tool
    emits the identical NPZ shards the inline path consumes, so no new conversion).

    Returns {"shp": (L,20) histogram, "combined": <AA><3Di> SaProt string} or None.

    conf_dir may hold batch_*.npz at its top level (`<job>/`) or under
    `unrelaxed/` — bioemu's sidechain_relax writes to out/unrelaxed/ on success
    but run-bioemu.sh flattens to out/ on relax failure — so glob recursively.

    A standalone job may hold MORE frames than this job's K; cap at num_samples
    so the histogram matches the inline path (which generates exactly K) and the
    K stored in model.json stays consistent between training and inference.
    """
    pdb_dir = work_dir / "pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    pdb_frames: list[Path] = []
    for npz_path in sorted(Path(conf_dir).glob("**/batch_*.npz")):
        pdb_frames.extend(npz_to_pdb(npz_path, pdb_dir / npz_path.stem))
        if num_samples is not None and len(pdb_frames) >= num_samples:
            break
    if num_samples is not None:
        if len(pdb_frames) < num_samples:
            print(f"[conformers] WARNING: {conf_dir} has only {len(pdb_frames)} frames "
                  f"but K={num_samples} requested — histogram built from the smaller set. "
                  f"Re-run the standalone BioEmu job with numSamples={num_samples} to match.", flush=True)
        pdb_frames = pdb_frames[:num_samples]
    if not pdb_frames:
        print(f"[conformers] No valid PDB frames from {conf_dir}")
        return None
    token_strs = []
    for pdb_file in pdb_frames:
        try:
            token_strs.append(foldseek_tokens_for_pdb(str(pdb_file)))
        except Exception as e:
            print(f"[conformers] Foldseek failed on {pdb_file.name}: {e}")
    token_strs = _normalize_frame_lengths(token_strs)
    if not token_strs:
        return None
    return _make_shp_entry(sequence, tokens_to_head_weights(token_strs),
                           consensus_3di_from_token_strs(token_strs))


def build_shp_map(
    sequences: list[str],
    num_samples: int,
    work_root: Path,
    msa_map: dict[str, Path] | None = None,
    conformer_map: dict[str, Path] | None = None,
) -> dict[str, dict]:
    """Build {seq: {"shp": (L,20) histogram, "combined": <AA><3Di> string}} per unique seq.

    The combined <AA><3Di> string is the static SaProt input (raw AA alone tokenizes to a
    single <unk> and the SHP fusion never fires); the histogram is the BioEmu dynamics
    enrichment SaProt fuses on top.

    If `conformer_map` is provided, read each sequence's precomputed BioEmu
    batch_*.npz (from standalone bioemu jobs fanned out in parallel) and skip
    the inline BioEmu run entirely — no GPU BioEmu in this job at all.
    Otherwise run BioEmu inline, passing the matching a3m from `msa_map` when
    present (skips the rate-limited ColabFold MSA fetch).
    """
    # Wipe across jobs: worker re-uses bioemu_work and seq_{i} is positional,
    # so a stale batch_*.npz from a prior job would contaminate the SHP tensor.
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for i, seq in enumerate(sequences):
        seq_dir = work_root / f"seq_{i}"
        if conformer_map is not None:
            conf_dir = conformer_map.get(seq)
            note = f" (precomputed={conf_dir.name})" if conf_dir else " (MISSING precomputed conformers)"
            print(f"[conformers] SHP {i + 1}/{len(sequences)}: len={len(seq)} K={num_samples}{note}", flush=True)
            entry = _shp_tensor_from_npz_dir(seq, conf_dir, seq_dir, num_samples=num_samples) if conf_dir else None
        else:
            msa_file = msa_map.get(seq) if msa_map else None
            msa_note = f" (a3m={msa_file.name})" if msa_file else " (no a3m — ColabFold API)"
            print(f"[bioemu] Sample {i + 1}/{len(sequences)}: len={len(seq)} K={num_samples}{msa_note}", flush=True)
            entry = _sequence_to_shp_tensor(seq, num_samples=num_samples, work_dir=seq_dir, msa_file=msa_file)
        if entry is not None:
            out[seq] = entry
    return out


def parse_a3m_query(a3m_path: Path) -> str | None:
    """Read the first sequence in an A3M file (the query the MSA was built for).

    A3M format: lines starting with `>` are headers, the next non-header line
    is the sequence. The first record is conventionally the query.
    """
    try:
        with open(a3m_path) as f:
            saw_header = False
            for line in f:
                if line.startswith(">"):
                    if saw_header:
                        break
                    saw_header = True
                    continue
                if saw_header and line.strip():
                    return line.strip().replace("-", "").upper()
    except OSError:
        return None
    return None


# How many unmatched sequences the error lists by row; the rest are only counted.
MAX_UNMATCHED_LISTED = 300


def _raise_unmatched_sequences(missing: list[str], *, artifact: str, action: str,
                               locations: dict[str, str] | None = None,
                               total: int | None = None, supplied: int | None = None,
                               unreadable: int = 0) -> None:
    """Raise a customer-actionable error for CSV sequences with no matching precomputed
    `artifact` (conformer / a3m), naming each by its CSV row + length so the customer can
    find it. The "matching is by exact sequence content" note covers the common confusion
    where the same protein is in the CSV at two lengths and only one was run.

    The first line is a whole sentence with the counts (unmatched of `total` unique CSV
    sequences, `supplied` files given, `unreadable` of those with no readable query
    sequence): the job page shows only that line, so the rows that follow must not be what
    completes it.

    Raises ValueError (not TamarindInputError) because this runs in the DynamicsPLM tool
    subprocess (run_scripts/), where the tamarind-utils-root `exceptions` module isn't on
    sys.path; the message reaches the customer via output.log either way.
    """
    locations = locations or {}
    of_total = f" of {total}" if total else ""
    among = ""
    if supplied is not None:
        among = f" among the {supplied} supplied"
        if unreadable:
            among += f" ({unreadable} of them held no readable sequence)"
    lines = []
    for s in missing[:MAX_UNMATCHED_LISTED]:
        where = locations.get(s) or f"sequence starting {s[:12]}…"
        lines.append(f"  - {where} ({len(s)} residues)")
    more = (f"\n  (and {len(missing) - MAX_UNMATCHED_LISTED} more)"
            if len(missing) > MAX_UNMATCHED_LISTED else "")
    raise ValueError(
        f"{len(missing)}{of_total} unique CSV sequence(s) have no matching precomputed {artifact}"
        f"{among}. Matching is by exact sequence content, not protein name. {action} each, or "
        f"remove the rows that use them; the unmatched rows are listed in the job log.\n"
        f"(The same protein at two different lengths needs a separate {artifact} for each.)\n"
        + "\n".join(lines) + more
    )


def build_msa_map(unique_seqs: list[str], a3m_paths: list[Path],
                  locations: dict[str, str] | None = None) -> dict[str, Path]:
    """Map each unique sequence to the a3m file whose query matches it.

    Match is by query-sequence content (case-insensitive, gaps stripped). Order
    of a3m_paths is irrelevant — the file's own query header is the source of truth.
    Raises ValueError listing the unmatched sequences so the customer-facing
    error message can name them explicitly.
    """
    by_query: dict[str, Path] = {}
    unreadable = 0
    for path in a3m_paths:
        query = parse_a3m_query(path)
        if query:
            by_query[query] = path
        else:
            unreadable += 1
    out: dict[str, Path] = {}
    missing: list[str] = []
    for seq in unique_seqs:
        match = by_query.get(seq.upper())
        if match is not None:
            out[seq] = match
        else:
            missing.append(seq)
    if missing:
        _raise_unmatched_sequences(
            missing, artifact="a3m file",
            action="Generate an MSA (a3m) for", locations=locations,
            total=len(unique_seqs), supplied=len(a3m_paths), unreadable=unreadable,
        )
    return out


def parse_npz_query(conf_dir: Path) -> str | None:
    """Read the query sequence a precomputed bioemu job sampled, from the
    `sequence` key of its first batch_*.npz. Used as the content-match key
    (filename / order irrelevant), mirroring parse_a3m_query for MSAs.
    """
    npzs = sorted(Path(conf_dir).glob("**/batch_*.npz"))
    if not npzs:
        return None
    try:
        # allow_pickle=False: untrusted NPZ (see npz_to_pdb).
        data = np.load(npzs[0], allow_pickle=False)
        if "sequence" not in data:
            return None
        return _coerce_sequence_to_1letter(data["sequence"]).replace("-", "").upper()
    except Exception:
        return None


def build_conformer_map(unique_seqs: list[str], conformer_dirs: list[Path],
                        locations: dict[str, str] | None = None) -> dict[str, Path]:
    """Map each unique sequence to the local dir holding its precomputed bioemu
    batch_*.npz, matched by the NPZ's own `sequence` query. Same content-match
    contract as build_msa_map — order / filename independent. Raises ValueError
    naming the unmatched sequences so the customer-facing error can list them.
    """
    by_query: dict[str, Path] = {}
    unreadable = 0
    for d in conformer_dirs:
        query = parse_npz_query(d)
        if query:
            by_query[query] = Path(d)
        else:
            unreadable += 1
    out: dict[str, Path] = {}
    missing: list[str] = []
    for seq in unique_seqs:
        match = by_query.get(seq.upper())
        if match is not None:
            out[seq] = match
        else:
            missing.append(seq)
    if missing:
        _raise_unmatched_sequences(
            missing, artifact="BioEmu conformer output",
            action="Run a standalone BioEmu job on", locations=locations,
            total=len(unique_seqs), supplied=len(conformer_dirs), unreadable=unreadable,
        )
    return out


# ────────────────────────────────────────────────────────────────────────────────
# LMDB writes (with SHP keys when available)
# ────────────────────────────────────────────────────────────────────────────────


def write_metadata(out_dir: Path, task: str, label_classes: list[str] | None = None,
                   conformers: int | None = None) -> None:
    metadata = {"task": task}
    if label_classes is not None:
        metadata["label_classes"] = label_classes
    if conformers is not None:
        metadata["conformers"] = conformers
    with open(out_dir / "model.json", "w") as f:
        json.dump(metadata, f)


def classification_metrics_from_predictions(csv_path: str) -> dict | None:
    """Compute held-out classification metrics from upstream test_predictions.csv.

    The file is tab-separated with no header: <name_1> [<name_2>] <prob_0> .. <prob_k-1> <label>.
    Returns None for regression-shaped output (single prediction column) or an unreadable file.
    All metrics are numpy-only (no sklearn) so this adds no image dependency.
    """
    import pandas as pd
    try:
        df = pd.read_csv(csv_path, sep="\t", header=None)
    except Exception:
        return None
    if len(df) == 0 or df.shape[1] < 3:
        return None
    y = df.iloc[:, -1].to_numpy()
    probs = df.iloc[:, :-1].select_dtypes("number").to_numpy()
    if probs.shape[1] < 2:
        return None  # regression / single-value output — no class metrics
    n_classes = probs.shape[1]
    pred = probs.argmax(axis=1)
    y = y.astype(int)
    acc = float((pred == y).mean())
    out = {"test_accuracy": round(acc, 4), "n_test": len(y), "n_classes": int(n_classes)}

    # Binary: add AUROC, AUPRC, and precision/recall at the argmax threshold.
    if n_classes == 2:
        scores = probs[:, 1]
        out["test_auroc"] = round(_binary_auroc(y, scores), 4)
        out["test_auprc"] = round(_binary_auprc(y, scores), 4)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        out["test_precision"] = round(prec, 4)
        out["test_recall"] = round(rec, 4)
        # F1 from the unrounded precision/recall (round once) so it matches sklearn exactly.
        out["test_f1"] = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
        out["test_positives"] = int((y == 1).sum())
        out["test_negatives"] = int((y == 0).sum())
    return out


def _binary_auroc(y, scores) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney U) identity. Ties get average rank."""
    import numpy as np
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5  # undefined with one class present; report chance
    order = scores.argsort()
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks within tied score groups
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_auprc(y, scores) -> float:
    """Average precision (area under precision-recall), threshold-grouped so ties don't
    make the result depend on row order. Precision/recall are evaluated once per DISTINCT
    score (all rows at a tied score cross the threshold together), matching sklearn."""
    import numpy as np
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = scores.argsort()[::-1]
    y_sorted = y[order]
    s_sorted = scores[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    # Keep only the last index of each tied-score run (the threshold boundary).
    distinct_end = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp_t = tp[distinct_end]
    fp_t = fp[distinct_end]
    precision = tp_t / np.maximum(tp_t + fp_t, 1)
    recall = tp_t / n_pos
    # AP = sum of precision * (recall increment) over threshold groups.
    ap = 0.0
    prev_recall = 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - prev_recall)
        prev_recall = r
    return float(ap)


def detect_label_schema(labels) -> tuple[str, list[str] | None]:
    """Infer task subtype + class list from a label column.

    Rules:
      - Float dtype with any non-integer value → regression (continuous target).
      - Numeric dtype with >20 distinct values → regression (high-cardinality int
        treated as continuous; customer can resubmit as float for stricter typing).
      - Anything else → classification with the sorted distinct values as class labels.
        No cap on classes: 50-way string labels (e.g. enzyme commission classes)
        route to the classification model, which has `Linear(hidden, num_labels)`
        and supports arbitrary widths.
    """
    import pandas as pd
    arr = pd.Series(labels).dropna()
    if pd.api.types.is_float_dtype(arr) and not all(arr == arr.astype(int)):
        return ("regression", None)
    distinct = sorted(arr.unique().tolist())
    if pd.api.types.is_numeric_dtype(arr) and len(distinct) > 20:
        return ("regression", None)
    return ("classification", [str(c) for c in distinct])


def stratified_split(df, frac: float, task_subtype: str, seed: int = 20000812, test_frac: float = 0):
    """Split df into (train, valid, test). `frac` is held out for validation; `test_frac`
    is the test size, or 0 to make test the same size as validation (so 2*frac total).
    Classification/PPI splits are stratified per label so rare classes stay represented
    in all three; regression falls back to a plain shuffle.

    frac<=0 returns (df, df, df) — the legacy train==valid==test behavior, preserved as
    the default so existing customers' runs don't silently change.
    """
    import pandas as pd
    if frac <= 0 or len(df) < 6:
        return df, df, df
    frac = min(frac, 0.45)  # cap so train keeps >=10% even at the extreme

    def _take(group):
        g = group.sample(frac=1.0, random_state=seed)
        n = len(g)
        n_hold = max(1, int(round(n * frac)))
        # Guarantee at least one row stays in train for every group.
        n_hold = min(n_hold, max(0, n - 1) // 2)
        if test_frac <= 0:
            # Legacy: validation and test are the same size, capped jointly as they always were.
            valid = g.iloc[:n_hold]
            test = g.iloc[n_hold:2 * n_hold]
            train = g.iloc[2 * n_hold:]
            return train, valid, test
        n_test = min(max(1, int(round(n * min(test_frac, 0.45)))), max(0, n - 1 - n_hold))
        valid = g.iloc[:n_hold]
        test = g.iloc[n_hold:n_hold + n_test]
        train = g.iloc[n_hold + n_test:]
        return train, valid, test

    if task_subtype == "regression":
        groups = [df]
    else:
        groups = [grp for _, grp in df.groupby("label", sort=False)]

    trains, valids, tests = [], [], []
    for grp in groups:
        tr, va, te = _take(grp)
        # A class too small to put a row in BOTH valid and test (n_hold rounded to 0)
        # would be absent from the held-out sets, so a per-class metric on them is
        # misleading. Require every group to be represented in both; else fall back
        # to all-train rather than report a deceptively concrete held-out number.
        if len(va) == 0 or len(te) == 0:
            return df, df, df
        trains.append(tr)
        valids.append(va)
        tests.append(te)
    train = pd.concat(trains).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    valid = pd.concat(valids).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test = pd.concat(tests).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train, valid, test


SPLIT_COLUMN_VALUES = ("train", "val", "test")


def column_split(df, split_column: str):
    """Split df by the customer's own split column: rows labelled train, val, test.

    The submit check (get_inputs) has already required the column, its three values and
    at least one row in val and test, so this only partitions. Returns (train, valid, test)
    as fresh frames with the split column dropped.
    """
    labels = df[split_column].astype(str).str.strip().str.lower()
    parts = [df[labels == name].drop(columns=[split_column]).reset_index(drop=True)
             for name in SPLIT_COLUMN_VALUES]
    return parts[0], parts[1], parts[2]


# Class weighting 'balanced' draws the train split through a WeightedRandomSampler (loss weighting is a no-op at
# batch_size=1). The sampler is wired in the vendored dataset/lmdb_dataset.py and enabled by TAMARIND_SAMPLER_WEIGHTS_FILE.


def compute_sample_weights(df, label_classes: list[str], class_weights: list[float]) -> list[float]:
    """Per-row sampler weight = the row's class weight, in df (== LMDB key) order."""
    by_class = {str(c): float(w) for c, w in zip(label_classes, class_weights)}
    return [by_class.get(str(v), 1.0) for v in df["label"].tolist()]


def compute_class_weights(df, label_classes: list[str], task_subtype: str) -> list[float] | None:
    """Inverse-frequency class weights (sklearn `class_weight='balanced'`):
    w[c] = N / (n_classes * count[c]), indexed to match `label_classes` (the same
    order _encode_label maps labels to). Returns None for regression or when any
    class is absent from df (can't weight a class with zero support).

    Counts come from the TRAIN split's labels so the loss weighting matches what the
    model actually sees, not the full dataset.
    """
    if task_subtype != "classification" or not label_classes:
        return None
    import pandas as pd
    labels = pd.Series(df["label"]).astype(str)
    n = len(labels)
    k = len(label_classes)
    counts = [int((labels == c).sum()) for c in label_classes]
    if any(c == 0 for c in counts):
        return None
    return [round(n / (k * c), 6) for c in counts]


def _encode_label(raw, task_subtype: str, label_classes: list[str] | None):
    """Coerce a CSV label cell to the dtype the training/inference path expects.

    Classification: map to the integer index in `label_classes` (LabelEncoder
    semantics, so string labels like "active" / "inactive" work just as well as
    "0" / "1"). Regression: cast to float. Raises ValueError with a customer-facing
    message if a classification value isn't in label_classes (ValueError not
    TamarindInputError: the tamarind-utils-root `exceptions` module isn't on sys.path
    in this tool subprocess; the message reaches the customer via output.log anyway).
    """
    if task_subtype == "regression":
        return float(raw)
    key = str(raw)
    if label_classes and key in label_classes:
        return label_classes.index(key)
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"Label value {raw!r} not in detected class list {label_classes}. "
            f"Make sure every label in the CSV is one of the trained classes."
        )


def _seq_field(raw_seq: str, shp_map: dict[str, dict] | None, what: str) -> tuple[str, list | None]:
    """Resolve the LMDB seq field to SaProt's combined <AA><3Di> string (+ its histogram).

    When the sequence has an SHP entry, the seq field is the combined string the SaProt
    structure-aware tokenizer needs; raw AA alone tokenizes to a single <unk> and the SHP
    fusion in base.py never fires (the model is then blind to protein identity). Falls back
    to raw AA only when no conformers were built for this sequence (logged), so the row at
    least trains sequence-only instead of crashing — but that row gets no dynamics fusion."""
    if shp_map and raw_seq in shp_map:
        entry = shp_map[raw_seq]
        return entry["combined"], entry["shp"]
    if shp_map is not None:
        print(f"[dynamicsplm] WARNING: no conformer/3Di for {what} (len={len(raw_seq)}); "
              f"storing raw AA — this row trains sequence-only with NO structure fusion", flush=True)
    return raw_seq, None


# On the platform (gVisor) a mapped LMDB file is charged to the sandbox's memory at its full map size, so a huge map can leave no
# memory free and get the tool killed (measured on staging for the saprot tool: one lmdb.open with a 10 TB map took MemAvailable from
# 25.8 GB to 0 kB). The write map therefore starts small and doubles when LMDB reports it full; the transaction that hit the limit is
# abandoned and the whole write starts again on the larger map, so the rows written are the same as with a 10 GiB map.
_LMDB_START_MAP_SIZE = 64 * 1024 * 1024


def _write_lmdb(out_lmdb_path: str, fill) -> None:
    """Create the LMDB at out_lmdb_path and run fill(txn) in one write transaction, growing the map on MapFullError."""
    import lmdb
    map_size = _LMDB_START_MAP_SIZE
    while True:
        shutil.rmtree(out_lmdb_path, ignore_errors=True)  # a path reused by an earlier run (or an abandoned try) must not keep its rows
        env = lmdb.open(out_lmdb_path, map_size=map_size)
        try:
            with env.begin(write=True) as txn:
                fill(txn)
            return
        except lmdb.MapFullError:
            map_size *= 2
        finally:
            env.close()


def write_ppi_lmdb(df, out_lmdb_path: str, shp_map: dict[str, dict] | None = None,
                   label_classes: list[str] | None = None) -> None:
    """Per-pair LMDB for PPI training. seq_1/seq_2 carry SaProt's combined <AA><3Di>
    string (from each sequence's SHP entry); shp_1/shp_2 carry the dynamics histogram."""
    classes = label_classes or ["0", "1"]

    def fill(txn):
        for i, row in enumerate(df.itertuples(index=False)):
            seq_1, shp_1 = _seq_field(row.sequence_a, shp_map, f"row {i} protein A")
            seq_2, shp_2 = _seq_field(row.sequence_b, shp_map, f"row {i} protein B")
            payload = {
                "seq_1": seq_1,
                "seq_2": seq_2,
                "label": _encode_label(row.label, "classification", classes),
                "name_1": f"row_{i}_a",
                "name_2": f"row_{i}_b",
            }
            if shp_1 is not None:
                payload["shp_1"] = shp_1
            if shp_2 is not None:
                payload["shp_2"] = shp_2
            txn.put(str(i).encode(), json.dumps(payload).encode())
        txn.put(b"length", str(len(df)).encode())

    _write_lmdb(out_lmdb_path, fill)


def write_property_lmdb(df, out_lmdb_path: str, task_subtype: str,
                        shp_map: dict[str, dict] | None = None,
                        label_classes: list[str] | None = None) -> None:
    """Per-sequence LMDB for Sequence Property. seq carries SaProt's combined <AA><3Di>
    string (from the SHP entry); shp carries the dynamics histogram.

    Key naming differs between subtypes to match the upstream dataset classes:
      classification → DynamicPLMClassificationDataset reads entry["label"]
      regression     → DynamicPLMRegressionDataset reads entry["fitness"]
    """
    label_key = "fitness" if task_subtype == "regression" else "label"

    def fill(txn):
        for i, row in enumerate(df.itertuples(index=False)):
            value = _encode_label(row.label, task_subtype, label_classes)
            seq, shp = _seq_field(row.sequence, shp_map, f"row {i}")
            payload = {
                "seq": seq,
                label_key: value,
                "name": f"row_{i}",
            }
            if shp is not None:
                payload["shp"] = shp
            txn.put(str(i).encode(), json.dumps(payload).encode())
        txn.put(b"length", str(len(df)).encode())

    _write_lmdb(out_lmdb_path, fill)


# ────────────────────────────────────────────────────────────────────────────────
# Training YAML emission
# ────────────────────────────────────────────────────────────────────────────────


def emit_training_yaml(
    task: str, out_path: Path, train_lmdb: Path, valid_lmdb: Path,
    epochs: int, learning_rate: float, out_dir: Path, num_labels: int | None = None,
    test_lmdb: Path | None = None,
) -> Path:
    """Build a per-job YAML config matching upstream's config/<task>/dynamic_plm.yaml shape.

    test_lmdb defaults to valid_lmdb (legacy behavior + inference, which reuses one set
    for all three). Finetune passes a distinct held-out set when validationSplit>0.
    """
    if test_lmdb is None:
        test_lmdb = valid_lmdb
    if task == "ppi":
        model_py_path = "dynamic_plm/dynamic_plm_ppi_model"
        dataset_py_path = "dynamic_plm/dynamic_plm_ppi_dataset"
        model_kwargs = {"config_path": SAPROT_WEIGHTS_PATH, "load_pretrained": True}
    elif task == "property":
        if num_labels is not None:
            model_py_path = "dynamic_plm/dynamic_plm_classification_model"
            dataset_py_path = "dynamic_plm/dynamic_plm_classification_dataset"
            model_kwargs = {"config_path": SAPROT_WEIGHTS_PATH, "load_pretrained": True, "num_labels": num_labels}
        else:
            model_py_path = "dynamic_plm/dynamic_plm_regression_model"
            dataset_py_path = "dynamic_plm/dynamic_plm_regression_dataset"
            model_kwargs = {"config_path": SAPROT_WEIGHTS_PATH, "load_pretrained": True}
    else:
        raise ValueError(f"Unknown task: {task}. Expected 'ppi' or 'property'.")

    job_out = str(out_dir)
    config = {
        "setting": {
            "seed": 20000812,
            "os_environ": {
                "WANDB_API_KEY": None,
                "WANDB_RUN_ID": None,
                "CUDA_VISIBLE_DEVICES": "0",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": 48528,
                "WORLD_SIZE": 1,
                "NODE_RANK": 0,
                # The trainer is one process, but the vendored models need a process group (abstract_model.py calls
                # dist.get_rank() when it saves). The group is gloo over the loopback interface: NCCL's bootstrap died at the
                # first collective inside the platform's sandbox ("Net : Connect to <address> failed : Software caused connection
                # abort", staging jobs dplm-sweep-1 and dplm-sweep-2), and gloo's default interface choice warns "Unable to
                # resolve hostname to a (local) address" before it falls back to loopback. An environment that already sets
                # one of these wins (see run_trainer).
                "GLOO_SOCKET_IFNAME": "lo",
            },
        },
        "model": {
            "model_py_path": model_py_path,
            "kwargs": model_kwargs,
            "lr_scheduler_kwargs": {"last_epoch": -1, "init_lr": learning_rate, "on_use": False},
            "optimizer_kwargs": {"betas": [0.9, 0.98], "weight_decay": 0.01},
            "save_path": os.path.join(job_out, "model.pth"),
            "test_result_path": os.path.join(job_out, "test_predictions.csv"),
        },
        "dataset": {
            "dataset_py_path": dataset_py_path,
            "dataloader_kwargs": {"batch_size": 1, "num_workers": int(os.environ.get("DPLM_NUM_WORKERS", "4"))},
            "train_lmdb": str(train_lmdb),
            "valid_lmdb": str(valid_lmdb),
            "test_lmdb": str(test_lmdb),
            "kwargs": {"tokenizer": SAPROT_WEIGHTS_PATH, "plddt_threshold": None},
        },
        "Trainer": {
            "max_epochs": epochs,
            "log_every_n_steps": 1,
            "strategy": {"find_unused_parameters": True, "process_group_backend": "gloo"},
            "logger": False,
            "enable_checkpointing": False,
            "val_check_interval": 0.5,
            "accelerator": os.environ.get("DPLM_ACCELERATOR", "gpu"),
            "devices": 1,
            "num_nodes": 1,
            "accumulate_grad_batches": 16,
            "precision": int(os.environ.get("DPLM_PRECISION", "16")),
            "num_sanity_val_steps": 0,
        },
    }
    # DPLM_ACCELERATOR / DPLM_PRECISION / DPLM_NUM_WORKERS exist for the CPU smoke test only; the platform uses the defaults.
    with open(out_path, "w") as f:
        yaml.safe_dump(config, f)
    return out_path
