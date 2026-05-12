"""RNA class prediction from sequence using secondary-structure signals.

Primary path: ViennaRNA's RNAfold gives a dot-bracket structure from which we
derive paired_fraction and n_hairpins, then apply a deterministic rule.

Fallback path (if ViennaRNA is not installed): length-only heuristic, same as
the old logic, so the API never crashes.
"""
from __future__ import annotations

import re
from typing import Any

try:
    import RNA  # type: ignore
    _VIENNA_AVAILABLE = True
except Exception:
    _VIENNA_AVAILABLE = False


def _paired_fraction(dot_bracket: str) -> float:
    if not dot_bracket:
        return 0.0
    paired = sum(1 for ch in dot_bracket if ch in "()")
    return paired / len(dot_bracket)


def _count_hairpins(dot_bracket: str) -> int:
    """Count innermost hairpin loops: a '(' followed by one or more '.' then ')'."""
    return len(re.findall(r"\(\.+\)", dot_bracket))


def _apply_rule(
    rna_len: int,
    num_rna_chains: int,
    paired_fraction: float,
    n_hairpins: int,
) -> str:
    # Order matters: most specific first.
    # Class labels mirror the expert curation in data_table.xls:
    # "single-stranded" = a single RNA chain (may fold into small hairpin),
    # "loop" = larger single chain with prominent loop architecture,
    # "duplex" = two strands base-pairing,
    # "tRNA" = canonical tRNA fold,
    # "small fragment" = very short RNA,
    # "misc" = anything else.
    if rna_len <= 8:
        return "class_V_small_fragment"
    if num_rna_chains >= 2 and paired_fraction > 0.4:
        return "class_II_duplex"
    if 70 <= rna_len <= 95 and n_hairpins >= 3:
        return "class_III_tRNA"
    # Short single-chain RNAs (incl. small stem-loops like U2 stem-loop IV)
    # were curated as "single-stranded" in the training set.
    if num_rna_chains == 1 and rna_len <= 30:
        return "class_I_single_stranded"
    # Larger single chains with prominent loop architecture.
    if num_rna_chains == 1 and paired_fraction > 0.3 and n_hairpins >= 1:
        return "class_IV_loop"
    if paired_fraction < 0.1:
        return "class_I_single_stranded"
    return "class_VI_misc"


def _length_only_class(rna_len: int) -> str:
    """Legacy fallback when ViennaRNA is not available."""
    if rna_len >= 70:
        return "class_III_tRNA"
    if rna_len >= 25:
        return "class_II_duplex"
    if rna_len <= 8:
        return "class_V_small_fragment"
    if rna_len <= 15:
        return "class_IV_loop"
    if rna_len <= 24:
        return "class_I_single_stranded"
    return "class_VI_misc"


def classify_rna(sequence: str, num_rna_chains: int = 1) -> dict[str, Any]:
    """Return rna_class and the structural signals used to derive it.

    Output dict keys:
      - rna_class              PredPRBA-style label
      - rna_len                length of normalized sequence
      - num_rna_chains         number of RNA chains in the complex
      - paired_fraction        fraction of bases paired (None if fallback used)
      - n_hairpins             count of hairpin loops (None if fallback used)
      - dot_bracket            ViennaRNA secondary-structure string
      - mfe_kcal_mol           minimum free energy of the fold
      - method                 "viennarna_rnafold" | "length_only_fallback"
    """
    seq = sequence.upper().replace("T", "U")
    rna_len = len(seq)

    result: dict[str, Any] = {
        "rna_class": "class_VI_misc",
        "rna_len": rna_len,
        "num_rna_chains": num_rna_chains,
        "paired_fraction": None,
        "n_hairpins": None,
        "dot_bracket": None,
        "mfe_kcal_mol": None,
        "method": "length_only_fallback",
    }

    if _VIENNA_AVAILABLE and rna_len > 0:
        try:
            dot_bracket, mfe = RNA.fold(seq)
            paired_frac = _paired_fraction(dot_bracket)
            n_hairpins = _count_hairpins(dot_bracket)
            result.update(
                {
                    "dot_bracket": dot_bracket,
                    "mfe_kcal_mol": float(mfe),
                    "paired_fraction": paired_frac,
                    "n_hairpins": n_hairpins,
                    "method": "viennarna_rnafold",
                    "rna_class": _apply_rule(
                        rna_len=rna_len,
                        num_rna_chains=num_rna_chains,
                        paired_fraction=paired_frac,
                        n_hairpins=n_hairpins,
                    ),
                }
            )
            return result
        except Exception as exc:  # pragma: no cover
            result["vienna_error"] = str(exc)

    # Fallback
    result["rna_class"] = _length_only_class(rna_len)
    return result
