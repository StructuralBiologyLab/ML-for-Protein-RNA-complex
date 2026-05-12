from __future__ import annotations


def normalize_protein_sequence(seq: str) -> str:
    cleaned = seq.strip().upper()
    return "".join(ch for ch in cleaned if "A" <= ch <= "Z")


def normalize_rna_sequence(seq: str) -> str:
    cleaned = seq.strip().upper().replace("T", "U")
    return "".join(ch for ch in cleaned if ch in {"A", "U", "C", "G"})


def _query_only_msa_dict(sequence: str) -> dict:
    # OpenFold3 NIM expects MSA as: main_db -> csv -> { alignment, format }.
    # A query-only alignment is a single-row CSV with the query sequence.
    return {
        "main_db": {
            "csv": {
                "alignment": f"key,sequence\n-1,{sequence}",
                "format": "csv",
            }
        }
    }


def _chain_id_for_index(idx: int) -> str:
    """Map 0 -> 'A', 1 -> 'B', ... 25 -> 'Z', 26 -> 'AA', etc."""
    letters = ""
    n = idx
    while True:
        letters = chr(ord("A") + (n % 26)) + letters
        n = n // 26 - 1
        if n < 0:
            break
    return letters


def build_openfold3_request(
    protein_sequence: str | None = None,
    rna_sequence: str = "",
    job_name: str = "job",
    protein_sequences: list[str] | None = None,
) -> dict:
    """Build an OpenFold3 NIM request.

    Accepts either a single `protein_sequence` (back-compat) or a list of
    `protein_sequences` (one per protein chain). RNA is assigned the next
    available chain letter after the proteins.
    """
    proteins_raw: list[str]
    if protein_sequences:
        proteins_raw = list(protein_sequences)
    elif protein_sequence:
        proteins_raw = [protein_sequence]
    else:
        proteins_raw = []

    proteins = [normalize_protein_sequence(p) for p in proteins_raw]
    proteins = [p for p in proteins if p]
    if not proteins:
        raise ValueError("At least one non-empty protein sequence is required.")

    rna = normalize_rna_sequence(rna_sequence)
    if not rna:
        raise ValueError("RNA sequence is required.")

    molecules: list[dict] = []
    for i, p in enumerate(proteins):
        molecules.append(
            {
                "type": "protein",
                "id": _chain_id_for_index(i),
                "sequence": p,
                "msa": _query_only_msa_dict(p),
            }
        )
    molecules.append(
        {
            "type": "rna",
            "id": _chain_id_for_index(len(proteins)),
            "sequence": rna,
            "msa": _query_only_msa_dict(rna),
        }
    )

    return {
        "request_id": job_name,
        "inputs": [
            {
                "input_id": job_name,
                "molecules": molecules,
                "output_format": "pdb",
            }
        ],
    }
