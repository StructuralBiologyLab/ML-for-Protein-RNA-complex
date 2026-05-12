from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd


RNA_CODES = {"A", "U", "C", "G", "ADE", "URA", "URI", "CYT", "GUA"}
AA_CODES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def _parse_residue_records(pdb_path: Path) -> tuple[int, int, int, int]:
    atom_count = 0
    protein_residues: set[tuple[str, str]] = set()
    rna_residues: set[tuple[str, str]] = set()
    sheet_records = 0

    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("SHEET"):
            sheet_records += 1
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue

        atom_count += 1
        resname = line[17:20].strip().upper()
        chain = line[21:22].strip() or "_"
        resid = line[22:27].strip() or "0"
        residue_key = (chain, resid)

        if resname in AA_CODES:
            protein_residues.add(residue_key)
        elif resname in RNA_CODES:
            rna_residues.add(residue_key)

    return atom_count, len(protein_residues), len(rna_residues), sheet_records


def _count_chars(seq: str, allowed: set[str]) -> int:
    return sum(1 for ch in seq.upper() if ch in allowed)


def _predict_rna_class(rna_len: int) -> str:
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


class AffinityPredictor:
    def __init__(self, model_bundle_path: Path):
        self.model_bundle_path = model_bundle_path
        self._bundle: dict[str, Any] | None = None

    def _load_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            with self.model_bundle_path.open("rb") as fp:
                self._bundle = pickle.load(fp)
        return self._bundle

    def _build_feature_row(
        self,
        protein_sequence: str,
        rna_sequence: str,
        pdb_path: Path,
    ) -> tuple[dict[str, float], str]:
        bundle = self._load_bundle()

        medians = {k: float(v) for k, v in bundle.get("feature_medians", {}).items()}
        features = dict(medians)

        atom_count, protein_residue_count, rna_residue_count, sheet_records = _parse_residue_records(pdb_path)

        protein_sequence = protein_sequence.upper()
        rna_sequence = rna_sequence.upper()
        rna_len = len(rna_sequence)

        polar_count = _count_chars(protein_sequence, {"S", "T", "N", "Q", "Y", "C"})
        aromatic_positive_count = _count_chars(protein_sequence, {"F", "Y", "W", "K", "R", "H"})
        protein_hbond_capacity = _count_chars(protein_sequence, {"D", "E", "N", "Q", "H", "S", "T", "K", "R", "Y", "C"})

        protein_residue_count = protein_residue_count or max(len(protein_sequence), 1)
        rna_residue_count = rna_residue_count or max(rna_len, 1)

        features["atom_count"] = float(atom_count)
        features["protein_residue_count"] = float(protein_residue_count)
        features["rna_residue_count"] = float(rna_residue_count)
        features["polar_count"] = float(polar_count)
        features["polar_pct"] = float(polar_count / max(protein_residue_count, 1))
        features["aromatic_positive_count"] = float(aromatic_positive_count)
        features["protein_hbond_capacity"] = float(protein_hbond_capacity)
        features["protein_hbond_capacity_pct"] = float(protein_hbond_capacity / max(protein_residue_count, 1))
        features["rna_c_count"] = float(rna_sequence.count("C"))
        features["rna_au_count"] = float(rna_sequence.count("A") + rna_sequence.count("U"))
        features["sheet_pct"] = float(sheet_records / max(protein_residue_count, 1))

        rna_class = _predict_rna_class(rna_len)
        return features, rna_class

    def predict_from_structure(
        self,
        protein_sequence: str,
        rna_sequence: str,
        pdb_path: Path,
        rna_class: str | None = None,
    ) -> dict[str, Any]:
        bundle = self._load_bundle()
        features, rna_class_fallback = self._build_feature_row(protein_sequence, rna_sequence, pdb_path)
        if rna_class is None:
            rna_class = rna_class_fallback

        group_models = bundle.get("group_models", {})
        selected_payload = group_models.get(rna_class)

        if selected_payload:
            selected_features = selected_payload.get("selected_features", [])
            model = selected_payload["model"]
            scope = "group"
        else:
            fallback = bundle["global_fallback"]
            selected_features = fallback.get("selected_features", [])
            model = fallback["model"]
            scope = "global_fallback"

        row = {feat: float(features.get(feat, 0.0)) for feat in selected_features}
        x = pd.DataFrame([row], columns=selected_features)
        affinity_score = float(model.predict(x)[0])

        return {
            "affinity_score": affinity_score,
            "predicted_rna_class": rna_class,
            "model_scope": scope,
            "used_features": selected_features,
            "feature_snapshot": row,
        }
