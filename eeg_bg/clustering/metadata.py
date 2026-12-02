"""TDbrain participant metadata and fine indication labels.

The participant workbook and the Non-MDD manifest are joined to the local
subject IDs.  The coarse folder label (Control / MDD / Non-MDD) is retained as
``cohort``; ``indication`` is the harmonised fine label, ``indication_top``
groups rare indications into ``Other``, and ``diagnosis_family`` is a broad
family used for stable clustering comparisons.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

MIN_TOP_COUNT = 10

_CANONICAL = {
    "ADHD": "ADHD",
    "TINNITUS": "TINNITUS",
    "DYSLEXIA": "DYSLEXIA",
    "PDD NOS": "PDD NOS",
    "MDD/BIPOLAR": "MDD/BIPOLAR",
}


def _clean_text(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = re.sub(r"\s+", " ", str(value).strip())
    return text


def canonical_indication(value) -> str:
    """Normalise case/whitespace variants without collapsing comorbidities."""
    text = _clean_text(value)
    if not text or text.upper() in ("NAN", "UNKNOWN", "<NOT_IN_XLSX>"):
        return "Unknown"
    upper = text.upper()
    if upper in _CANONICAL:
        return _CANONICAL[upper]
    # Keep composite labels but normalise known single components.
    parts = [part.strip() for part in upper.split("/") if part.strip()]
    parts = [_CANONICAL.get(part, part) for part in parts]
    return "/".join(parts)


def indication_family(value) -> str:
    """Map an indication to a broad, stable diagnosis family."""
    label = canonical_indication(value)
    if label == "Unknown":
        return "Unknown"
    upper = label.upper()
    if upper in ("HEALTHY", "HEALTHY CONTROL"):
        return "Healthy"
    if upper == "MDD":
        return "MDD"
    # Non-MDD comorbidities with MDD are kept separate from the MDD cohort.
    if "MDD" in upper or "BIPOLAR" in upper:
        return "MDD-comorbid"
    if "ADHD" in upper:
        return "ADHD"
    if upper in ("SMC", "BURNOUT"):
        return "SMC/Fatigue"
    if any(token in upper for token in ("OCD", "ANXIETY", "PANIC", "DEPERSONALIZATION", "DPS")):
        return "OCD/Anxiety"
    if any(token in upper for token in ("INSOMNIA", "TINNITUS")):
        return "Sleep/Tinnitus"
    if any(
        token in upper
        for token in (
            "PARKINSON", "STROKE", "TBI", "EPILEPSY", "MIGRAINE",
            "MSA-C", "WHIPLASH", "CONVERSION",
        )
    ):
        return "Neurological"
    if "PAIN" in upper:
        return "Pain"
    if any(
        token in upper
        for token in ("DYSLEXIA", "PDD", "ASD", "ASPERGER", "DYSPRAXIA", "GTS", "DYSCALCULIA")
    ):
        return "Developmental"
    return "Other"


def _subject_id(value) -> str | None:
    match = re.search(r"(sub-\d+)", str(value))
    return match.group(1) if match else None


def _load_xlsx(path: str | Path) -> pd.DataFrame:
    frame = pd.read_excel(path)
    frame["subject"] = frame["TDBRAIN_ID"].map(_subject_id)
    frame = frame.dropna(subset=["subject"])
    frame["indication"] = frame["indication"].map(canonical_indication)
    frame = frame.sort_values("sessID")
    rows = []
    for subject, group in frame.groupby("subject", sort=True):
        valid = group[group["indication"] != "Unknown"]
        indication = (
            valid["indication"].iloc[0] if not valid.empty else "Unknown"
        )
        first = group.iloc[0]
        rows.append(
            {
                "subject": subject,
                "xlsx_indication": indication,
                "formal_status": _clean_text(first.get("formal_status")),
                "dataset": _clean_text(first.get("Dataset")),
                "age": first.get("age"),
                "gender": first.get("gender"),
            }
        )
    return pd.DataFrame(rows)


def _load_manifest(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["subject"] = frame["sub_id"].map(_subject_id)
    frame = frame.dropna(subset=["subject"])
    frame["manifest_indication"] = frame["indication"].map(canonical_indication)
    return (
        frame.sort_values("subject")
        .groupby("subject", as_index=False)
        .first()[["subject", "manifest_indication"]]
    )


def load_subject_metadata(
    subjects: pd.DataFrame,
    participants_xlsx: str | Path,
    nonmdd_manifest: str | Path,
) -> pd.DataFrame:
    """Return one metadata row per subject.

    Parameters
    ----------
    subjects : DataFrame with ``subject`` and ``cohort`` columns.
    """
    subjects = subjects.drop_duplicates("subject").copy()
    meta = subjects.copy()
    xlsx_path = Path(os.path.expanduser(str(participants_xlsx)))
    manifest_path = Path(os.path.expanduser(str(nonmdd_manifest)))
    if xlsx_path.exists():
        meta = meta.merge(_load_xlsx(xlsx_path), on="subject", how="left")
    else:
        meta["xlsx_indication"] = np.nan
        meta["formal_status"] = np.nan
        meta["dataset"] = np.nan
        meta["age"] = np.nan
        meta["gender"] = np.nan
    if manifest_path.exists():
        meta = meta.merge(_load_manifest(manifest_path), on="subject", how="left")
    else:
        meta["manifest_indication"] = np.nan

    indications = []
    for _, row in meta.iterrows():
        cohort = str(row["cohort"])
        xlsx_label = row.get("xlsx_indication")
        manifest_label = row.get("manifest_indication")
        if cohort == "Control":
            label = xlsx_label if _clean_text(xlsx_label) else "HEALTHY"
        elif cohort == "MDD":
            label = xlsx_label if _clean_text(xlsx_label) else "MDD"
        else:
            if _clean_text(manifest_label) and canonical_indication(manifest_label) != "Unknown":
                label = manifest_label
            elif _clean_text(xlsx_label):
                label = xlsx_label
            else:
                label = "Unknown"
        indications.append(canonical_indication(label))
    meta["indication"] = indications
    meta["diagnosis_family"] = meta["indication"].map(indication_family)

    # Group rare exact indications into Other.  Control/MDD labels are always
    # retained; the threshold is applied to the harmonised fine labels.
    counts = meta["indication"].value_counts()
    keep = set(counts[counts >= MIN_TOP_COUNT].index)
    keep.update({"HEALTHY", "MDD", "Unknown"})
    # Never map the cohort anchors into Other.
    meta["indication_top"] = [
        label if label in keep else "Other" for label in meta["indication"]
    ]
    # Keep a readable display label for the anchors.
    meta["indication_top"] = meta["indication_top"].replace(
        {"HEALTHY": "HEALTHY", "Unknown": "Unknown"}
    )
    return meta


def annotate_labels(
    labels: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    """Join fine metadata onto a label frame by subject."""
    columns = [
        "subject", "indication", "indication_top", "diagnosis_family",
        "formal_status", "dataset", "age", "gender",
    ]
    available = [
        column for column in columns
        if column in metadata.columns and column != "cohort"
    ]
    return labels.merge(
        metadata[available], on="subject", how="left"
    )
