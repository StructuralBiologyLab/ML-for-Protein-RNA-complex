from __future__ import annotations

import json
import math
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from config.settings import get_settings
from services.affinity_predictor import AffinityPredictor
from services.nvidia_nim_client import NvidiaNimClient
from services.request_builder import (
    build_openfold3_request,
    normalize_protein_sequence,
    normalize_rna_sequence,
)
from services.rna_classifier import classify_rna
from services.structure_parser import detect_format, extract_structure_text


router = APIRouter(tags=["prediction"])

settings = get_settings()
nim_client = NvidiaNimClient(settings)
predictor = AffinityPredictor(settings.model_bundle_path)

# Gas constant in kcal/(mol*K). RT at 298 K ~= 0.5924 kcal/mol.
_R_KCAL_PER_MOL_K = 1.987204258e-3


def _delta_g_to_kd_pkd(delta_g_kcal_mol: float, temperature_k: float = 298.0) -> tuple[float, float]:
    """ΔG = RT ln(Kd) => Kd = exp(ΔG / RT). Returns (Kd in Molar, pKd)."""
    rt = _R_KCAL_PER_MOL_K * temperature_k
    kd = math.exp(delta_g_kcal_mol / rt)
    pkd = -math.log10(kd) if kd > 0 else float("nan")
    return kd, pkd


def _debug_dir() -> Path:
    d = settings.temp_dir.parent / "debug"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _quality_label(plddt: float | None, iptm: float | None) -> str:
    """Single-glance trust label based on pLDDT and iPTM thresholds."""
    if plddt is None and iptm is None:
        return "unknown"
    plddt_v = plddt if plddt is not None else 0.0
    iptm_v = iptm if iptm is not None else 0.0
    if plddt_v >= 70 and iptm_v >= 0.6:
        return "high"
    if plddt_v >= 50 and iptm_v >= 0.4:
        return "medium"
    return "low"


def _extract_fold_confidence(fold_response: dict) -> dict:
    """Pull confidence scores from OpenFold3 NIM response shape:
    outputs[0].structures_with_scores[0].{confidence_score, complex_plddt_score, ...}
    """
    out: dict = {
        "confidence_score": None,
        "complex_plddt_score": None,
        "complex_pde_score": None,
        "ptm_score": None,
        "iptm_score": None,
        "quality": "unknown",
        "notes": (
            "pLDDT 0-100 (>=70 reliable, 50-70 ok, <50 unreliable). "
            "iPTM 0-1 (>=0.6 reliable interface, 0.4-0.6 ok, <0.4 unreliable)."
        ),
    }
    try:
        outputs = fold_response.get("outputs") or []
        if not outputs:
            return out
        sws = outputs[0].get("structures_with_scores") or []
        if not sws:
            return out
        s0 = sws[0]
        for k in ("confidence_score", "complex_plddt_score", "complex_pde_score", "ptm_score", "iptm_score"):
            v = s0.get(k)
            if isinstance(v, (int, float)):
                out[k] = float(v)
        out["quality"] = _quality_label(out["complex_plddt_score"], out["iptm_score"])
    except Exception:
        pass
    return out


def _save_debug_artifacts(job_name: str, response: dict, structure_text: str | None, fmt: str) -> dict:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = _debug_dir() / f"{stamp}_{job_name}"
    paths: dict[str, str] = {}

    try:
        json_path = base.with_suffix(".response.json")
        json_path.write_text(json.dumps(response, indent=2), encoding="utf-8")
        paths["response_json"] = str(json_path)
    except Exception:
        pass

    if structure_text:
        try:
            struct_path = base.with_suffix(f".{fmt}")
            struct_path.write_text(structure_text, encoding="utf-8")
            paths["structure_file"] = str(struct_path)
        except Exception:
            pass

    return paths


@router.post("/predict-affinity", response_model=PredictionResponse)
def predict_affinity(payload: PredictionRequest) -> PredictionResponse:
    # Accept either a list of protein sequences or a single one.
    raw_proteins: list[str] = []
    if payload.protein_sequences:
        raw_proteins = list(payload.protein_sequences)
    elif payload.protein_sequence:
        raw_proteins = [payload.protein_sequence]

    proteins = [normalize_protein_sequence(p) for p in raw_proteins]
    proteins = [p for p in proteins if p]
    rna = normalize_rna_sequence(payload.rna_sequence)

    if not proteins:
        raise HTTPException(
            status_code=400,
            detail="At least one non-empty protein sequence is required.",
        )
    if not rna:
        raise HTTPException(status_code=400, detail="RNA sequence is empty after normalization")

    # Concatenated protein used for composition-based ML features. The structure
    # parser in AffinityPredictor already accounts for every chain in the PDB.
    protein_concat = "".join(proteins)

    job_name = str(payload.metadata.get("job_name", "demo_run_001"))

    request_json = build_openfold3_request(
        protein_sequences=proteins,
        rna_sequence=rna,
        job_name=job_name,
    )

    # 1. Call NIM and capture the raw response.
    try:
        fold_response = nim_client.submit_and_wait(request_json)
    except Exception as exc:
        # Save whatever request we sent for debugging.
        _save_debug_artifacts(job_name, {"error": str(exc), "request": request_json}, None, "pdb")
        raise HTTPException(status_code=502, detail=f"NIM call failed: {exc}") from exc

    # 2. Extract structure text (pdb or cif).
    try:
        structure_text = extract_structure_text(fold_response)
    except Exception as exc:
        debug_paths = _save_debug_artifacts(job_name, fold_response, None, "pdb")
        raise HTTPException(
            status_code=502,
            detail={
                "message": f"Structure generation failed: {exc}",
                "debug_paths": debug_paths,
                "response_keys_top_level": list(fold_response.keys()) if isinstance(fold_response, dict) else None,
            },
        ) from exc

    fmt = detect_format(structure_text)
    debug_paths = _save_debug_artifacts(job_name, fold_response, structure_text, fmt)

    # 3. Run affinity predictor on the saved structure file.
    struct_path = Path(debug_paths["structure_file"]) if "structure_file" in debug_paths else None
    if struct_path is None:
        raise HTTPException(status_code=500, detail="Failed to persist structure file")

    # Classify RNA from sequence (ViennaRNA if available, else length fallback).
    rna_classification = classify_rna(rna, num_rna_chains=1)

    try:
        pred = predictor.predict_from_structure(
            protein_sequence=protein_concat,
            rna_sequence=rna,
            pdb_path=struct_path,
            rna_class=rna_classification["rna_class"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=f"Model bundle missing: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Affinity prediction failed: {exc}") from exc

    delta_g = float(pred["affinity_score"])
    temperature_k = 298.0
    kd_molar, pkd = _delta_g_to_kd_pkd(delta_g, temperature_k=temperature_k)

    return PredictionResponse(
        status="success",
        affinity_score=delta_g,
        predicted_rna_class=pred["predicted_rna_class"],
        model_scope=pred["model_scope"],
        used_features=pred["used_features"],
        structure_source=str(fold_response.get("source", "unknown")),
        job_id=fold_response.get("job_id"),
        details={
            "job_name": job_name,
            "num_protein_chains": len(proteins),
            "protein_chain_lengths": [len(p) for p in proteins],
            "rna_length": len(rna),
            "feature_snapshot": pred.get("feature_snapshot", {}),
            "structure_format": fmt,
            "debug_paths": debug_paths,
            "rna_classification": rna_classification,
            "fold_confidence": _extract_fold_confidence(fold_response),
            "affinity": {
                "delta_g_kcal_mol": delta_g,
                "kd_molar": kd_molar,
                "kd_nanomolar": kd_molar * 1e9,
                "pkd": pkd,
                "temperature_k": temperature_k,
                "notes": "delta_g is the model output (target). Kd and pKd derived from Kd = exp(delta_g / RT) at T=298K.",
            },
        },
    )
