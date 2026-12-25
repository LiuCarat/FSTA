"""Shared configuration and atlas helpers for the ABIDE-I case study."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEMORYEC_ROOT = PROJECT_ROOT / "MemoryEC"
ABIDE_ROOT = PROJECT_ROOT / "dataset" / "ABIDE-I"
ROI_DIR = ABIDE_ROOT / "cpac" / "filt_noglobal"
PHENOTYPE_PATH = ABIDE_ROOT / "Phenotypic_Processing.csv"
ATLAS_PATH = PROJECT_ROOT / "dataset" / "atlas" / "AAL116_MNI152NLin6Asym.nii.gz"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "MemoryEC" / "outputs" / "case_study"
RAW_DATA_DIR = DEFAULT_OUTPUT_DIR / "raw_data"
STATISTICS_DIR = DEFAULT_OUTPUT_DIR / "statistics"
BRAINNET_DIR = DEFAULT_OUTPUT_DIR / "brainnet"
CHORD_DIR = DEFAULT_OUTPUT_DIR / "chord"
REPRESENTATIVE_DIR = DEFAULT_OUTPUT_DIR / "representative_pairs"
RELATION_ANALYSIS_DIR = DEFAULT_OUTPUT_DIR / "relation_analysis"
DEFAULT_CHECKPOINT = (
    MEMORYEC_ROOT
    / "outputs"
    / "classification"
    / "MemoryEC_ABIDE-I_C-PAC_best_seeds42_lag5_i16_svm-rbf-scale_c1-5-10"
    / "seed_42"
    / "simulation_pretrain"
    / "MemoryEC_best.pt"
)
ROI_COUNT = 90


AAL90_LABELS = [
    (2001, "Precentral_L"), (2002, "Precentral_R"),
    (2101, "Frontal_Sup_L"), (2102, "Frontal_Sup_R"),
    (2111, "Frontal_Sup_Orb_L"), (2112, "Frontal_Sup_Orb_R"),
    (2201, "Frontal_Mid_L"), (2202, "Frontal_Mid_R"),
    (2211, "Frontal_Mid_Orb_L"), (2212, "Frontal_Mid_Orb_R"),
    (2301, "Frontal_Inf_Oper_L"), (2302, "Frontal_Inf_Oper_R"),
    (2311, "Frontal_Inf_Tri_L"), (2312, "Frontal_Inf_Tri_R"),
    (2321, "Frontal_Inf_Orb_L"), (2322, "Frontal_Inf_Orb_R"),
    (2331, "Rolandic_Oper_L"), (2332, "Rolandic_Oper_R"),
    (2401, "Supp_Motor_Area_L"), (2402, "Supp_Motor_Area_R"),
    (2501, "Olfactory_L"), (2502, "Olfactory_R"),
    (2601, "Frontal_Sup_Medial_L"), (2602, "Frontal_Sup_Medial_R"),
    (2611, "Frontal_Med_Orb_L"), (2612, "Frontal_Med_Orb_R"),
    (2701, "Rectus_L"), (2702, "Rectus_R"),
    (3001, "Insula_L"), (3002, "Insula_R"),
    (4001, "Cingulum_Ant_L"), (4002, "Cingulum_Ant_R"),
    (4011, "Cingulum_Mid_L"), (4012, "Cingulum_Mid_R"),
    (4021, "Cingulum_Post_L"), (4022, "Cingulum_Post_R"),
    (4101, "Hippocampus_L"), (4102, "Hippocampus_R"),
    (4111, "ParaHippocampal_L"), (4112, "ParaHippocampal_R"),
    (4201, "Amygdala_L"), (4202, "Amygdala_R"),
    (5001, "Calcarine_L"), (5002, "Calcarine_R"),
    (5011, "Cuneus_L"), (5012, "Cuneus_R"),
    (5021, "Lingual_L"), (5022, "Lingual_R"),
    (5101, "Occipital_Sup_L"), (5102, "Occipital_Sup_R"),
    (5201, "Occipital_Mid_L"), (5202, "Occipital_Mid_R"),
    (5301, "Occipital_Inf_L"), (5302, "Occipital_Inf_R"),
    (5401, "Fusiform_L"), (5402, "Fusiform_R"),
    (6001, "Postcentral_L"), (6002, "Postcentral_R"),
    (6101, "Parietal_Sup_L"), (6102, "Parietal_Sup_R"),
    (6201, "Parietal_Inf_L"), (6202, "Parietal_Inf_R"),
    (6211, "SupraMarginal_L"), (6212, "SupraMarginal_R"),
    (6221, "Angular_L"), (6222, "Angular_R"),
    (6301, "Precuneus_L"), (6302, "Precuneus_R"),
    (6401, "Paracentral_Lobule_L"), (6402, "Paracentral_Lobule_R"),
    (7001, "Caudate_L"), (7002, "Caudate_R"),
    (7011, "Putamen_L"), (7012, "Putamen_R"),
    (7021, "Pallidum_L"), (7022, "Pallidum_R"),
    (7101, "Thalamus_L"), (7102, "Thalamus_R"),
    (8101, "Heschl_L"), (8102, "Heschl_R"),
    (8111, "Temporal_Sup_L"), (8112, "Temporal_Sup_R"),
    (8121, "Temporal_Pole_Sup_L"), (8122, "Temporal_Pole_Sup_R"),
    (8201, "Temporal_Mid_L"), (8202, "Temporal_Mid_R"),
    (8211, "Temporal_Pole_Mid_L"), (8212, "Temporal_Pole_Mid_R"),
    (8301, "Temporal_Inf_L"), (8302, "Temporal_Inf_R"),
]


def aal_system(label: str) -> str:
    """Return an explicit, auditable anatomical-functional system grouping."""
    if label.startswith(("Precentral", "Postcentral", "Supp_Motor", "Paracentral", "Rolandic")):
        return "Sensorimotor"
    if label.startswith(("Calcarine", "Cuneus", "Lingual", "Occipital", "Fusiform")):
        return "Visual"
    if label.startswith(("Caudate", "Putamen", "Pallidum", "Thalamus")):
        return "Subcortical"
    if label.startswith(("Heschl", "Temporal_Sup")):
        return "Auditory"
    if label.startswith(("Temporal_Pole", "Temporal_Mid", "Temporal_Inf")):
        return "Temporal_Association"
    if label.startswith(("Parietal_Sup", "Parietal_Inf", "SupraMarginal")):
        return "Parietal_Attention"
    if label.startswith(("Angular", "Precuneus", "Cingulum_Post", "Cingulum_Mid")):
        return "Cingulo_Default"
    if label.startswith(("Insula", "Cingulum_Ant")):
        return "Salience"
    if label.startswith(("Olfactory", "Rectus", "Hippocampus", "ParaHippocampal", "Amygdala")):
        return "Limbic"
    if "Orb" in label:
        return "Orbitofrontal_Limbic"
    return "Frontal_Executive"


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def safe_float(value: str | None) -> float:
    if value is None or value.strip() == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    result = np.full(p_values.shape, np.nan, dtype=float)
    finite = np.isfinite(p_values)
    values = p_values[finite]
    if values.size == 0:
        return result
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * values.size / np.arange(1, values.size + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    result[finite] = restored
    return result


def build_design(metadata: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    age = np.asarray([safe_float(row["age"]) for row in metadata])
    sex = np.asarray([safe_float(row["sex_code"]) for row in metadata])
    motion = np.asarray([safe_float(row["mean_fd"]) for row in metadata])
    diagnosis = np.asarray([int(row["label_asd"]) for row in metadata], dtype=float)
    sites = np.asarray([row["site"] for row in metadata])
    complete = np.isfinite(age) & np.isfinite(sex) & np.isfinite(motion)
    site_levels = sorted(set(sites[complete]))
    columns = [np.ones(complete.sum()), diagnosis[complete]]
    names = ["intercept", "diagnosis_asd"]
    for values, name in ((age[complete], "age"), (sex[complete], "sex_code"), (motion[complete], "mean_fd")):
        scale = values.std(ddof=1)
        columns.append((values - values.mean()) / scale if scale > 0 else np.zeros_like(values))
        names.append(name)
    for site in site_levels[1:]:
        columns.append((sites[complete] == site).astype(float))
        names.append(f"site_{site}")
    return np.column_stack(columns), complete, names


def hc3_ols(design: np.ndarray, outcomes: np.ndarray) -> dict[str, np.ndarray]:
    outcomes = np.asarray(outcomes, dtype=float)
    if outcomes.ndim == 1:
        outcomes = outcomes[:, None]
    inverse = np.linalg.pinv(design.T @ design)
    beta = inverse @ design.T @ outcomes
    residual = outcomes - design @ beta
    leverage = np.sum((design @ inverse) * design, axis=1)
    diagnosis_influence = design @ inverse[:, 1]
    adjusted_residual = residual / np.clip(1.0 - leverage[:, None], 1e-8, None)
    variance = np.sum((diagnosis_influence[:, None] * adjusted_residual) ** 2, axis=0)
    standard_error = np.sqrt(variance)
    degrees_of_freedom = max(design.shape[0] - np.linalg.matrix_rank(design), 1)
    p_value = 2.0 * stats.t.sf(np.abs(beta[1] / standard_error), degrees_of_freedom)
    critical = stats.t.ppf(0.975, degrees_of_freedom)
    residual_scale = np.sqrt(np.sum(residual**2, axis=0) / degrees_of_freedom)
    standardized = beta[1] / np.where(residual_scale > 0, residual_scale, np.nan)
    return {
        "beta": beta[1],
        "se": standard_error,
        "ci_low": beta[1] - critical * standard_error,
        "ci_high": beta[1] + critical * standard_error,
        "p": p_value,
        "standardized": standardized,
        "standardized_ci_low": (beta[1] - critical * standard_error) / residual_scale,
        "standardized_ci_high": (beta[1] + critical * standard_error) / residual_scale,
        "df": np.asarray(degrees_of_freedom),
    }
