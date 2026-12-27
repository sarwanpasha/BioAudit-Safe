"""BioAudit-Safe second protein foundation-model family benchmark (ProtT5 / Ankh).

Runs the EXACT BioAudit-Safe v3 protocol implemented in src/run_pilot.py (same CAS-SAE training,
same Exp 1 / Exp 2 / Exp 3 evaluation, same baselines, same JSON output schema) on non-ESM
encoder protein LMs:

  * Rostlab/prot_t5_xl_half_uniref50-enc  (ProtT5-XL encoder, 24 layers, d_model 1024)
  * ElnaggarLab/ankh-base                (Ankh base, 48 encoder layers, d_model 768)
  * ElnaggarLab/ankh-large               (Ankh large, 48 encoder layers, d_model 1536)

Only the representation extraction is family-specific. Everything downstream is executed by
run_pilot.main() itself (no copied evaluation code), so results are directly comparable with
the ESM-2 runs.

Token -> residue alignment (verified on all 660 dataset records, see tests/test_second_family_alignment.py):
  * ProtT5: residues must be space-separated and [UZOB] mapped to X. Tokens = [r_0 .. r_{L-1}, </s>].
            Residue i is token index i. Slice hidden[0:L].
  * Ankh:   raw residue string, no spaces (spaces become <unk>). Tokens = [<unk>, r_0 .. r_{L-1}, </s>].
            Residue i is token index i+1. Slice hidden[1:1+L].
Every sequence is checked token-by-token against its residues and hidden.shape[0] == len(seq_trunc);
any mismatch raises instead of silently shifting active-site indices.

Layer indexing matches ESM-2: hidden_states[0] = embeddings, hidden_states[l] = output of encoder
block l (l = 1..N-1), hidden_states[N] = last block output after the final layer norm.
audit_layers = {N//2, 3N//4, N}, identical rule to run_pilot.py.

Usage (same flags as run_pilot.py):
  python src/run_second_family.py --model Rostlab/prot_t5_xl_half_uniref50-enc \
      --data data/bioaudit_uniprot_twilight.json --d_nuis 16 --sae_mult 4 --sae_k 24 \
      --sae_epochs 20 --top_q 8 --top_m 32 --seed 42 --out results/vista_prott5_xl_v3_seed42.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pilot  # noqa: E402

PROTT5_IDS = {"Rostlab/prot_t5_xl_half_uniref50-enc", "Rostlab/prot_t5_xl_uniref50"}
ANKH_IDS = {"ElnaggarLab/ankh-base", "ElnaggarLab/ankh-large"}
RARE_TO_X = str.maketrans({"U": "X", "Z": "X", "O": "X", "B": "X"})


class AlignmentError(RuntimeError):
    pass


def family_of(model_id: str) -> str:
    mid = model_id.rstrip("/")
    name = Path(mid).name.lower()
    if mid in PROTT5_IDS or "prot_t5" in name or "prott5" in name:
        return "prott5"
    if mid in ANKH_IDS or "ankh" in name:
        return "ankh"
    if "esm" in name:
        return "esm2"
    raise ValueError(f"Unknown protein LM family for model '{model_id}'. "
                     "Supported: ProtT5 (prot_t5), Ankh (ankh), ESM-2 (esm).")


def preprocess_sequence(seq: str, family: str) -> str:
    """ProtT5 expects space-separated residues with [UZOB] -> X; Ankh expects the raw residue string."""
    if family == "prott5":
        return " ".join(seq.translate(RARE_TO_X))
    if family == "ankh":
        return seq
    raise ValueError(family)


def expected_tokens(seq: str, family: str):
    """Return (prefix_tokens, residue_tokens, suffix_tokens) expected from the tokenizer."""
    if family == "prott5":
        return [], ["▁" + c for c in seq.translate(RARE_TO_X)], ["</s>"]
    if family == "ankh":
        return ["<unk>"], list(seq), ["</s>"]
    raise ValueError(family)


def residue_offset(family: str) -> int:
    return 0 if family == "prott5" else 1


def check_token_alignment(tokenizer, seq: str, ids, family: str) -> None:
    """Raise AlignmentError unless token index offset+i is residue i of seq and the only extras are the
    known special tokens (ProtT5: trailing </s>; Ankh: leading <unk> + trailing </s>)."""
    toks = tokenizer.convert_ids_to_tokens(list(ids))
    pre, res, suf = expected_tokens(seq, family)
    want = pre + res + suf
    if len(toks) != len(want) or toks != want:
        # locate first difference for a useful message
        j = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), min(len(toks), len(want)))
        raise AlignmentError(
            f"[{family}] token/residue misalignment for sequence of length {len(seq)}: "
            f"got {len(toks)} tokens, expected {len(want)}; first difference at token {j}: "
            f"got {toks[max(0, j - 2):j + 3]} expected {want[max(0, j - 2):j + 3]}")


class _EncoderHandle:
    """Wraps a T5EncoderModel so run_pilot.main can read config.num_hidden_layers (T5 calls it num_layers)."""

    def __init__(self, model, family):
        self.model = model
        self.family = family
        self.config = model.config

    def to(self, device):
        self.model.to(device)
        return self

    def eval(self):
        self.model.eval()
        return self

    def __call__(self, *a, **kw):
        return self.model(*a, **kw)


def load_second_family(model_id: str, family: str):
    from transformers import AutoTokenizer, T5EncoderModel, T5Tokenizer
    if family == "prott5":
        try:
            tokenizer = T5Tokenizer.from_pretrained(model_id, legacy=False)
        except TypeError:
            tokenizer = T5Tokenizer.from_pretrained(model_id)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Force float32 weights for parity with the ESM-2 runs (ProtT5-XL ships float16 weights).
    try:
        model = T5EncoderModel.from_pretrained(model_id, dtype=torch.float32)
    except TypeError:
        model = T5EncoderModel.from_pretrained(model_id, torch_dtype=torch.float32)
    model = model.float()
    n_layers = int(getattr(model.config, "num_layers", 0) or 0)
    if n_layers <= 0:
        raise RuntimeError(f"Could not read encoder layer count from config of {model_id}")
    model.config.num_hidden_layers = n_layers
    return _EncoderHandle(model, family), tokenizer


@torch.no_grad()
def extract_second_family_features(handle, tokenizer, records, layers, device, max_len=384, batch_size=4):
    family = handle.family
    model = handle.model
    off = residue_offset(family)
    n_layers = int(model.config.num_hidden_layers)
    results = []
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        seqs = [r["sequence"][:max_len] for r in batch]
        texts = [preprocess_sequence(s, family) for s in seqs]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=True)
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        for b_idx, seq in enumerate(seqs):
            L = len(seq)
            n_tok = int(attn[b_idx].sum().item())
            if n_tok != L + off + 1:
                raise AlignmentError(f"[{family}] record {start + b_idx}: {n_tok} non-pad tokens for {L} residues "
                                     f"(expected {L + off + 1})")
            check_token_alignment(tokenizer, seq, input_ids[b_idx, :n_tok].tolist(), family)
        out = model(input_ids=input_ids.to(device), attention_mask=attn.to(device), output_hidden_states=True)
        hs_all = out.hidden_states
        if hs_all is None or len(hs_all) != n_layers + 1:
            raise RuntimeError(f"[{family}] expected {n_layers + 1} hidden-state tensors, got "
                               f"{None if hs_all is None else len(hs_all)}")
        if not torch.allclose(hs_all[-1].float(), out.last_hidden_state.float(), atol=1e-4, rtol=1e-4):
            raise RuntimeError(f"[{family}] hidden_states[-1] is not last_hidden_state; layer indexing differs")
        for b_idx, seq in enumerate(seqs):
            L = len(seq)
            layer_reps = {}
            for l in layers:
                hs = hs_all[l][b_idx, off:off + L].float().cpu().numpy()
                if hs.shape[0] != L:
                    raise AlignmentError(f"[{family}] layer {l}: hidden rows {hs.shape[0]} != residues {L}")
                if not np.isfinite(hs).all():
                    raise RuntimeError(f"[{family}] non-finite hidden states at layer {l}")
                layer_reps[l] = hs
            results.append({"layer_reps": layer_reps, "length": L})
    return results


def _patch_run_pilot(family: str, batch_size: int):
    orig_tok = run_pilot.AutoTokenizer
    orig_model = run_pilot.AutoModelForMaskedLM
    orig_extract = run_pilot.extract_esm_features

    state = {}

    class TokLoader:
        @staticmethod
        def from_pretrained(model_id, *a, **kw):
            if family_of(model_id) == "esm2":
                return orig_tok.from_pretrained(model_id, *a, **kw)
            handle, tok = load_second_family(model_id, family_of(model_id))
            state["handle"] = handle
            return tok

    class ModelLoader:
        @staticmethod
        def from_pretrained(model_id, *a, **kw):
            if family_of(model_id) == "esm2":
                return orig_model.from_pretrained(model_id, *a, **kw)
            return state["handle"]

    def extractor(model, tokenizer, records, layers, device, max_len=384, batch_size=8):
        if isinstance(model, _EncoderHandle):
            return extract_second_family_features(model, tokenizer, records, layers, device,
                                                  max_len=max_len, batch_size=batch_size)
        return orig_extract(model, tokenizer, records, layers, device, max_len=max_len, batch_size=batch_size)

    run_pilot.AutoTokenizer = TokLoader
    run_pilot.AutoModelForMaskedLM = ModelLoader
    run_pilot.extract_esm_features = extractor


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--model", default="Rostlab/prot_t5_xl_half_uniref50-enc")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--check_alignment_only", action="store_true",
                    help="Only verify tokenizer residue alignment on --data (no model weights needed).")
    ap.add_argument("--data", default="data/bioaudit_uniprot_twilight.json")
    known, _ = ap.parse_known_args()
    family = family_of(known.model)

    if known.check_alignment_only:
        from transformers import AutoTokenizer, T5Tokenizer
        tok = (T5Tokenizer if family == "prott5" else AutoTokenizer).from_pretrained(known.model)
        ds = json.loads(Path(known.data).read_text())
        recs = []
        for fd in ds["families"].values():
            recs += fd["train"] + fd["test_remote"]
        recs += ds["negatives"]["train"] + ds["negatives"]["test"]
        for i, r in enumerate(recs):
            s = r["sequence"][:384]
            ids = tok(preprocess_sequence(s, family))["input_ids"]
            check_token_alignment(tok, s, ids, family)
        print(f"[alignment] {known.model} ({family}): {len(recs)}/{len(recs)} records 1-to-1 aligned", flush=True)
        return

    if family == "esm2":
        print("[second-family] ESM-2 model requested; delegating unchanged to run_pilot.main()", flush=True)
        run_pilot.main()
        return

    # Remove wrapper-only flags before delegating to run_pilot's parser.
    argv = sys.argv[1:]
    cleaned = []
    skip = False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == "--check_alignment_only":
            continue
        if a == "--batch_size":
            skip = True
            continue
        if a.startswith("--batch_size="):
            continue
        cleaned.append(a)
    if "--model" not in cleaned and not any(a.startswith("--model=") for a in cleaned):
        cleaned += ["--model", known.model]
    sys.argv = [sys.argv[0]] + cleaned
    _patch_run_pilot(family, known.batch_size)
    print(f"[second-family] model={known.model} family={family} batch_size={known.batch_size}; "
          f"running run_pilot.main() protocol unchanged", flush=True)
    run_pilot.main()


if __name__ == "__main__":
    main()
