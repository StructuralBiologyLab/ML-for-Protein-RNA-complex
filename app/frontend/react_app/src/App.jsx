import { useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

function normalizeProtein(seq) {
  return seq.toUpperCase().replace(/[^A-Z]/g, "");
}

function normalizeRna(seq) {
  return seq.toUpperCase().replace(/[^AUCG]/g, "");
}

function App() {
  const [proteinSequences, setProteinSequences] = useState([""]);
  const [rnaSequence, setRnaSequence] = useState("");
  const [jobName, setJobName] = useState("demo_run_001");
  const [status, setStatus] = useState("Idle");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const isValidInput = useMemo(() => {
    const anyProtein = proteinSequences.some((s) => normalizeProtein(s).length > 0);
    return anyProtein && normalizeRna(rnaSequence).length > 0;
  }, [proteinSequences, rnaSequence]);

  function updateProteinAt(index, value) {
    setProteinSequences((prev) => prev.map((s, i) => (i === index ? value : s)));
  }

  function addProteinChain() {
    setProteinSequences((prev) => [...prev, ""]);
  }

  function removeProteinChain(index) {
    setProteinSequences((prev) =>
      prev.length <= 1 ? prev : prev.filter((_, i) => i !== index)
    );
  }

  async function onSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    const normalizedProteins = proteinSequences
      .map(normalizeProtein)
      .filter((s) => s.length > 0);
    const normalizedRna = normalizeRna(rnaSequence);

    if (normalizedProteins.length === 0 || !normalizedRna) {
      setError("Please enter at least one valid protein sequence and an RNA sequence.");
      return;
    }

    setLoading(true);
    try {
      setStatus("Sending to NVIDIA NIM...");

      const payload = {
        protein_sequences: normalizedProteins,
        rna_sequence: normalizedRna,
        metadata: {
          job_name: jobName || "demo_run_001",
        },
      };

      setStatus("Folding in Cloud...");
      const response = await fetch(`${API_BASE_URL}/predict-affinity`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || `Request failed with status ${response.status}`);
      }

      setStatus("Running Affinity ML Model...");
      const data = await response.json();
      setResult(data);
      setStatus("Completed");
    } catch (err) {
      setStatus("Failed");
      setError(err instanceof Error ? err.message : "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="card">
        <h1>MTP2 Protein-RNA Affinity Predictor</h1>
        <p className="muted">Enter one or more protein sequences and one RNA sequence to predict the binding affinity of the complex.</p>

        <form onSubmit={onSubmit} className="form">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <label>Protein Sequences ({proteinSequences.length} chain{proteinSequences.length === 1 ? "" : "s"})</label>
            <button
              type="button"
              onClick={addProteinChain}
              disabled={loading}
              style={{ padding: "4px 10px", fontSize: "0.85rem" }}
            >
              + Add Protein Chain
            </button>
          </div>

          {proteinSequences.map((seq, idx) => {
            const chainId = String.fromCharCode(65 + idx); // A, B, C, ...
            return (
              <div key={idx} style={{ marginBottom: "0.5rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.2rem" }}>
                  <span style={{ fontSize: "0.85rem", color: "#666" }}>
                    Chain <strong>{chainId}</strong> ({normalizeProtein(seq).length} aa)
                  </span>
                  {proteinSequences.length > 1 ? (
                    <button
                      type="button"
                      onClick={() => removeProteinChain(idx)}
                      disabled={loading}
                      style={{ padding: "2px 8px", fontSize: "0.8rem", color: "#a00" }}
                    >
                      Remove
                    </button>
                  ) : null}
                </div>
                <textarea
                  rows={5}
                  placeholder={idx === 0 ? "Example: MKTAYIAKQRQISFVKSHFS..." : "Optional additional protein chain"}
                  value={seq}
                  onChange={(e) => updateProteinAt(idx, e.target.value)}
                  disabled={loading}
                  style={{ width: "100%" }}
                />
              </div>
            );
          })}

          <label htmlFor="rna">RNA Sequence (A/U/C/G)</label>
          <textarea
            id="rna"
            rows={5}
            placeholder="Example: AUGCUAACG..."
            value={rnaSequence}
            onChange={(e) => setRnaSequence(e.target.value)}
            disabled={loading}
          />

          <label htmlFor="jobName">Job Name</label>
          <input
            id="jobName"
            type="text"
            value={jobName}
            onChange={(e) => setJobName(e.target.value)}
            disabled={loading}
          />

          <button type="submit" disabled={loading || !isValidInput}>
            {loading ? "Running..." : "Predict Affinity"}
          </button>
        </form>

        <div className="status-block">
          <strong>Status:</strong> <span>{status}</span>
        </div>

        {error ? <div className="error">{error}</div> : null}

        {result ? <ResultView result={result} /> : null}
      </section>
    </main>
  );
}

const CLASS_LABELS = {
  class_I_single_stranded: "Single-stranded",
  class_II_duplex: "Duplex",
  class_III_tRNA: "tRNA",
  class_IV_loop: "Loop",
  class_V_small_fragment: "Small fragment",
  class_VI_misc: "Miscellaneous",
};

function deltaGToKd(dG, T = 298.15) {
  const R = 1.987204258e-3;
  return Math.exp(dG / (R * T));
}

function formatKd(kd) {
  if (kd >= 1e-3) return `${(kd * 1e3).toFixed(2)} mM`;
  if (kd >= 1e-6) return `${(kd * 1e6).toFixed(2)} µM`;
  if (kd >= 1e-9) return `${(kd * 1e9).toFixed(2)} nM`;
  if (kd >= 1e-12) return `${(kd * 1e12).toFixed(2)} pM`;
  return `${kd.toExponential(2)} M`;
}

function ResultView({ result }) {
  const dG = result.affinity_score;
  const kd = deltaGToKd(dG);
  const pKd = -Math.log10(kd);
  const rnaClass = CLASS_LABELS[result.predicted_rna_class] || result.predicted_rna_class;
  const featureNames = result.used_features || [];

  const details = result.details || {};
  const fold = details.fold_confidence || {};
  const rnaInfo = details.rna_classification || {};
  const featureSnapshot = details.feature_snapshot || {};

  const fmt = (v, d = 3) =>
    v === null || v === undefined || Number.isNaN(v) ? "-" : Number(v).toFixed(d);

  return (
    <div className="result">
      <h2>Prediction Result</h2>

      <h3>Affinity</h3>
      <p><strong>Status:</strong> {result.status}</p>
      <p><strong>Binding Free Energy (ΔG):</strong> {dG.toFixed(2)} kcal/mol</p>
      <p><strong>Dissociation Constant (Kd):</strong> {formatKd(kd)}</p>
      <p><strong>pKd:</strong> {pKd.toFixed(2)}</p>

      <h3>RNA Classification</h3>
      {/* <p><strong>Predicted RNA Class:</strong> {rnaClass}</p> */}
      {rnaInfo.paired_fraction !== undefined ? (
        <p><strong>Paired Fraction:</strong> {fmt(rnaInfo.paired_fraction)}</p>
      ) : null}
      {rnaInfo.hairpin_count !== undefined ? (
        <p><strong>Hairpin Count:</strong> {rnaInfo.hairpin_count}</p>
      ) : null}
      {rnaInfo.method ? (
        <p><strong>Classification Method:</strong> {rnaInfo.method}</p>
      ) : null}
      {rnaInfo.dot_bracket ? (
        <p>
          <strong>Secondary Structure (dot-bracket):</strong>{" "}
          <code style={{ wordBreak: "break-all" }}>{rnaInfo.dot_bracket}</code>
        </p>
      ) : null}

      <h3>Folded Structure Confidence</h3>
      <p><strong>Complex pLDDT:</strong> {fmt(fold.complex_plddt_score, 2)} (0-100, higher = better)</p>
      <p><strong>iPTM Score:</strong> {fmt(fold.iptm_score)} (0-1, higher = better interface)</p>
      <p><strong>PTM Score:</strong> {fmt(fold.ptm_score)}</p>
      <p><strong>Overall Confidence:</strong> {fmt(fold.confidence_score)}</p>
      <p><strong>Quality Label:</strong> {fold.quality || "unknown"}</p>

      <h3>Input Summary</h3>
      {details.num_protein_chains !== undefined ? (
        <p>
          <strong>Protein Chains:</strong> {details.num_protein_chains}
          {Array.isArray(details.protein_chain_lengths)
            ? ` (lengths: ${details.protein_chain_lengths.join(", ")} aa)`
            : ""}
        </p>
      ) : null}
      {details.rna_length !== undefined ? (
        <p><strong>RNA Length:</strong> {details.rna_length} nt</p>
      ) : null}

      <h3>Model Details</h3>
      <p><strong>Model Scope:</strong> {result.model_scope}</p>
      <p><strong>Structure Source:</strong> {result.structure_source}</p>
      {result.job_id ? <p><strong>Job ID:</strong> {result.job_id}</p> : null}

      <h3>Features Used</h3>
      {featureNames.length === 0 ? (
        <p>-</p>
      ) : (
        <ul>
          {featureNames.map((f) => (
            <li key={f}>
              <strong>{f}:</strong>{" "}
              {featureSnapshot[f] !== undefined ? fmt(featureSnapshot[f]) : "n/a"}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default App;
