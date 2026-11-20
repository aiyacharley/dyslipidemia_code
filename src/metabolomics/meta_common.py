# -*- coding: utf-8 -*-
"""Shared helpers for the t17 metabolome EDA layer.

Nothing here reads a raw file directly: every matrix comes from
``utils.io`` (constraint C4 -- the delivered LC-MS tables carry 331 sample
columns from the wider parent cohort and only 122 belong to this study, so a
naive ``read_csv`` silently mixes in 209 foreign subjects *and* leaves the rows
in an order that does not match ``metadata.txt``).

Design decisions encoded here
-----------------------------
* Feature identity is ``<MS2.name>_<MODE>``.  The six internal-standard rows
  (``IS1..IS3`` x POS/NEG) have no biological identity and no annotation score;
  they are dropped from every biological test but kept in the QC matrices.
* ``level`` is not an independent quality grade: it is a hard threshold on
  ``MS2.score`` (B(ii) >= 0.80 > B(iii) >= 0.30).  Both columns are therefore
  carried into every differential table so downstream confidence-stratified
  reporting (t5) can re-cut them.
* ``MS1.name``/``MS1.ppm`` are empty in both delivered files, so there is no
  MS1-level fallback identity.  Nothing here fabricates one.
* Chemical class is assigned from the ``MS2.name`` string by an explicit,
  ordered rule table (``classify``).  The rules are data-independent and
  inspectable, which is what makes the coverage numbers auditable.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from utils import io
from utils import stats as pstats

MODES = ("POS", "NEG")

#: Feature-id prefix -> internal standard marker.
IS_RE = re.compile(r"^IS(\d)_(POS|NEG)$")

# ---------------------------------------------------------------- sample order
def sample_id_number(sample_id: str) -> int:
    """Trailing integer of a sample id (``FCTJ_CH1976`` -> 1976).

    This is the only run-order surrogate available: no acquisition timestamp,
    plate or injection index was delivered.  Its validity is checked, not
    assumed -- see ``order_proxy_table``.
    """
    m = re.search(r"(\d+)$", sample_id)
    return int(m.group(1)) if m else -1


def raw_file_positions(mode: str) -> pd.DataFrame:
    """Position of each cohort sample inside the *raw* 331-column file.

    The column order of the delivered matrix is the acquisition order of the
    wider parent cohort, so this is a second, independent run-order proxy.  It
    is read through ``io._read_metab_raw`` for the column header only.
    """
    _, inten = io._read_metab_raw(mode)
    qc = set(inten.attrs["qc_columns"])
    cols = [c for c in inten.columns if c not in qc]
    cohort = set(io.analysis_samples())
    pos = pd.DataFrame({
        "SampleID": cols,
        "raw_position": np.arange(len(cols)),
        "in_cohort": [c in cohort for c in cols],
    })
    return pos


def order_proxy_table() -> pd.DataFrame:
    """Per-sample run-order proxies plus their mutual agreement."""
    S = io.analysis_samples()
    pos = raw_file_positions("POS")[["SampleID", "raw_position"]].set_index("SampleID")
    md = io.read_metadata()
    t = pd.DataFrame({
        "SampleID": S,
        "id_number": [sample_id_number(s) for s in S],
        "raw_position": pos.loc[S, "raw_position"].to_numpy(),
        "metadata_row": np.arange(1, len(S) + 1),
    }).set_index("SampleID")
    t["Group1"] = md.loc[S, "Group1"].to_numpy()
    t["Group2"] = md.loc[S, "Group2"].to_numpy()
    return t


# ---------------------------------------------------------------- annotation
def fix_name(name: str) -> str:
    """Repair the 4 names corrupted by a latin-1/utf-8 round trip.

    ``(Â±)-Tryptophan`` etc. arrive double-encoded; decoding through latin-1
    restores the ``±``.  Idempotent for clean names.
    """
    try:
        return name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def feature_table(mode: str) -> pd.DataFrame:
    """Annotation table for one mode, with hygiene columns added.

    Adds ``is_is`` (internal standard), ``name`` (mojibake-repaired
    ``ms2_name``), ``level`` as an ordered categorical and ``score_band``.
    """
    ann = io.metabolite_annotation(mode).copy()
    ann["name"] = [fix_name(n) for n in ann["ms2_name"]]
    ann["is_is"] = [bool(IS_RE.match(i)) for i in ann.index]
    ann["level"] = pd.Categorical(ann["level"], categories=["B(ii)", "B(iii)", "D"],
                                  ordered=True)
    ann["score_band"] = pd.cut(
        ann["ms2_score"], bins=[0.0, 0.30, 0.60, 0.80, 1.01],
        labels=["<0.30", "0.30-0.60", "0.60-0.80", ">=0.80"], right=False)
    ann["chemical_class"] = [classify(n) for n in ann["name"]]
    ann["is_lipid"] = [c in LIPID_CLASSES for c in ann["chemical_class"]]
    ann["is_plasmalogen"] = [bool(PLASMALOGEN_RE.search(n)) for n in ann["name"]]
    ann["is_alkyl_ether"] = [bool(ALKYL_ETHER_RE.search(n)) for n in ann["name"]]
    ann["is_diacyl_phospholipid"] = [
        bool(DIACYL_RE.search(n)) and not p and not a
        for n, p, a in zip(ann["name"], ann["is_plasmalogen"],
                           ann["is_alkyl_ether"])]
    return ann


# ---------------------------------------------------------------- chemical class
#: Ordered structural rule table (lipid classes first).  First match wins.
#: Every rule is CASE-SENSITIVE and anchored, because a case-insensitive
#: ``^CE`` would classify ``Ceanothine D`` and ``Cervonyl carnitine`` as sterols
#: and ``^PIP`` would classify ``Piperidine`` as a phosphoinositide.  Those two
#: errors were caught by inspecting the first draft of this table and are the
#: reason for the anchoring discipline.
CLASS_RULES: list[tuple[str, str]] = [
    # --- sphingolipids (before the phospho rules) ---
    (r"^SM[ (]|^stearoyl sphingomyelin$", "Sphingomyelin"),
    (r"^(Cer|HexCer|GlcCer|LacCer|SHexCer|CerP)\(|^Lactosylceramide",
     "Ceramide"),
    (r"^(Sphingosine|Phytosphingosine|Sphinganine)\b|"
     r"^N-(Palmitoyl|Lignoceroyl|Stearoyl)sphingosine", "Sphingoid base"),
    # --- glycerophospholipids ---
    # Long-form names ("1-O-hexadecyl-2-...-glycero-3-phosphocholine") are the
    # same class as the PC(...)/PE(...) shorthand and must not fall through to
    # "uncharacterised": that is how three real phospholipids were dropped from
    # the first lipid count.  Only the explicit "Lyso" prefix marks a lyso form.
    (r"^LysoPC\(|^LysoPC ", "LysoPC"),
    (r"^LysoPE\(|^LysoPE ", "LysoPE"),
    (r"glycero-3-phosphocholine$", "PC"),
    (r"glycero-3-phosphoethanolamine$", "PE"),
    (r"^PC\(", "PC"),
    (r"^PE\(", "PE"),
    (r"^PS\(", "PS"),
    (r"^PI\(", "PI"),
    (r"^PG\(", "PG"),
    (r"^PA\(", "PA"),
    (r"^PIP[0-9]", "PIP"),
    # --- neutral lipids: the core of the dyslipidaemia phenotype ---
    (r"^(TG|DG|MG)\(", "Neutral lipid (TG/DG/MG)"),
    (r"^(CE\(|Cholesterol|Cholesteryl|7-Ketocholesterol|Cholestanol|Coprostanol)",
     "Sterol"),
    # --- fatty-acyl conjugates ---
    (r"carnitine", "Acylcarnitine"),
    # --- short-chain fatty acids: the free acids only, not esters/derivatives ---
    (r"^(Acetic|Propionic|Butyric|Butanoic|Isobutyric|Valeric|Pentanoic|"
     r"Isovaleric|Hexanoic|Heptanoic|Octanoic) acid$", "Short-chain fatty acid"),
    # --- long-chain fatty acids and oxylipins (explicit membership, see below) ---
]

#: Long-chain fatty acids / oxylipins, named individually.  A regex on
#: ``oic acid$`` was tried first and swept in amino acids (``3-Aminoisobutanoic
#: acid``) and benzoic-acid xenobiotics, which would have inflated the lipid
#: count; membership is therefore explicit.
FFA_NAMES = {
    "Eicosapentaenoic acid", "Arachidonic acid", "Alpha-Linolenic acid",
    "Linoleic acid", "Linoelaidic acid", "Oleic acid", "Elaidic carnitine",
    "Palmitic acid", "Stearic acid", "Nervonic acid", "Petroselinic acid",
    "cis-Vaccenic acid", "Dodecanoic acid", "Capric acid", "Pelargonic acid",
    "Heptanoic acid", "Phytanic acid", "Stearidonic acid", "Hypogeic acid",
    "Bovinic acid", "Traumatic acid", "Octadecanedioic acid",
    "Hexadecanedioic acid", "Dodecanedioic acid", "Adipic acid",
    "Azelaic acid", "9-Decenoic acid", "12-Methyltridecanoic acid",
    "2-Hydroxystearic acid", "3-Hydroxycapric acid", "Hydroxyoctanoic acid",
    "16-Hydroxy hexadecanoic acid", "9,10-epoxyoctadecanoic acid",
    "13-L-Hydroperoxylinoleic acid", "13-OxoODE", "9,10-DHOME", "5,6-DHET",
    "8,9-DiHETrE", "15-KETE", "8-isoprostaglandin E2", "Resolvin D2",
    "Leukotriene B5", "Hepoxilin B3", "Alpha-dimorphecolic acid",
    "(10E,12Z)-(9S)-9-Hydroperoxyoctadeca-10,12-dienoic acid",
    "(9xi,10xi,12xi)-9,10-Dihydroxy-12-octadecenoic acid",
    "Cis-8,11,14,17-Eicosatetraenoic acid",
}

#: Bile acids present on this platform, named individually (there are six).
BILE_ACID_NAMES = {
    "Cholic acid", "Glycocholic acid", "Deoxycholic acid", "Allocholic acid",
    "Taurocholic acid", "Tauroursodeoxycholic acid", "Chenodeoxycholic acid",
    "Ursodeoxycholic acid", "Lithocholic acid", "Taurochenodeoxycholic acid",
}

#: Amino acids: the 20 standard plus the derivatives this platform names.
#: Membership test rather than a regex, because ``(ine|ate)$`` sweeps in
#: nucleobases and ``acid$`` sweeps in every xenobiotic carboxylic acid.
AA_NAMES = {
    "L-Alanine", "L-Arginine", "L-Asparagine", "L-Aspartic acid", "L-Cysteine",
    "L-Glutamine", "L-Glutamic acid", "Glycine", "L-Histidine", "L-Isoleucine",
    "L-Leucine", "L-Lysine", "L-Methionine", "L-Phenylalanine", "L-Proline",
    "L-Serine", "L-Threonine", "L-Tryptophan", "L-Tyrosine", "L-Valine",
    "(±)-erythro-Isoleucine", "(±)-Tryptophan", "L-Norleucine", "Norvaline",
    "L-Ornithine", "L-Citrulline", "L-Homoserine", "Sarcosine", "Taurine",
    "beta-Alanine", "L-Cystathionine", "L-Kynurenine", "Kynurenic acid",
    "5-Hydroxy-L-tryptophan", "N-Acetyl-L-phenylalanine", "N-Acetylleucine",
    "N-Acetylvaline", "N-Acetylhistidine", "N6-Methyllysine", "Pipecolic acid",
    "D-Proline", "D-Glutamine", "4-Hydroxyproline", "Racemethionine",
    "N-Acetyl-L-alanine", "N-Acetyl-L-methionine", "N-Acetylglutamine",
    "N-Acetylornithine", "N-Formyl-L-methionine", "N-methyl-L-glutamic Acid",
    "3-Aminoisobutanoic acid", "2-Aminoisobutyric acid", "2-Oxoarginine",
    "gamma-Aminobutyric acid", "2-Aminoisobutyric acid", "(E)-Urocanic acid",
    "Trans-urocanate", "Homocysteine thiolactone", "S-Prenyl-L-cysteine",
    "4-Guanidinobutanoic acid", "Pipecolic acid", "Isowillardiine",
}

#: Nucleobases, nucleosides and nucleotides, named individually.
NUCLEOTIDE_NAMES = {
    "Adenine", "Adenosine", "Guanosine", "Inosine", "Cytidine", "Cytosine",
    "Uracil", "Uridine", "Thymine", "Hypoxanthine", "Xanthine", "Guanine",
    "Purine", "Pyrimidine", "Pseudouridine", "Ribothymidine", "Deoxyuridine",
    "Deoxycytidine", "1-Methyladenosine", "1-Methylguanosine", "5-Methylcytidine",
    "N4-Acetylcytidine", "1-Methylhypoxanthine", "3-Methylguanine",
    "3-Methylcytosine", "3,7-Dimethyluric acid", "Allantoin", "Orotidine",
    "Arabinosylhypoxanthine", "Deoxyribose 1-phosphate",
    "Deoxyribose 5-phosphate", "Nicotinamide adenine dinucleotide",
    "5'-Methylthioadenosine", "Sepiapterin", "Tetrahydroneopterin",
    "Riboflavin", "Pantothenic acid", "Niacinamide", "Pyridoxal 5'-phosphate",
    "Trigonelline", "1-Methylnicotinamide",
}

#: Classes whose abundance is the phenotype under study (see ``LIPID_CLASSES``).
LIPID_CLASSES = {
    "PC", "LysoPC", "PE", "LysoPE", "PS", "PI", "PG", "PA", "PIP",
    "Sphingomyelin", "Ceramide", "Sphingoid base", "Neutral lipid (TG/DG/MG)",
    "Sterol", "Acylcarnitine", "Fatty acid / oxylipin", "Bile acid",
}

#: Vinyl-ether (plasmalogen) linkage.  The delivered names write the ether chain
#: either first -- ``PC(P-16:0/18:2)`` -- or second: ``PE(20:5/P-18:0)``.  An
#: anchored ``^P-`` pattern therefore catches only the first notation and
#: silently under-counts plasmalogens by more than half; the lookbehind below
#: matches the ``P-`` chain anywhere inside the name.  ``P-`` must be followed by
#: a carbon count so that ``PIP`` / ``PE(P-`` style tokens are handled and a bare
#: letter sequence is not mistaken for an ether.
PLASMALOGEN_RE = re.compile(r"(?<![A-Za-z0-9])P-\d")

#: Alkyl-ether (plasmanyl, ``O-``) linkage, kept separate from the vinyl ether
#: because only plasmalogens are labile antioxidants with a distinct literature.
ALKYL_ETHER_RE = re.compile(r"(?<![A-Za-z0-9])O-\d")

#: Diacyl glycerophospholipid (both chains ester-linked) -- the contrast class.
DIACYL_RE = re.compile(r"^(PC|PE|PG|PS|PI|PA)\(")

#: Classes that would be needed to explain a hepatic / bile-acid / amino-acid
#: catabolism story (the only clinical signal that survived adjustment).
HEPATIC_AXIS_NAMES = {
    "Taurine", "Glycine", "Choline", "Glycerophosphocholine", "Phosphorylcholine",
    "Betaine", "Betaine aldehyde", "Proline betaine", "Trimethylamine N-oxide",
    "Trimethylaminoacetone", "Indoxyl sulfate", "p-Cresol sulfate",
    "Biliverdin", "L-Urobilinogen", "Creatine", "Creatinine", "Sarcosine",
    "L-Carnitine", "L-Acetylcarnitine", "Phenylacetylglutamine",
    "Phenylacetylglycine", "Acetylglycine", "Isovalerylglycine",
    "Isobutyrylglycine", "Capryloylglycine", "Vinylacetylglycine",
    "N-Ornithyl-L-taurine",
}


#: Carotenoids / terpenoids.  These are diet-derived lipophilic pigments that
#: co-elute with the lipid fraction and show up in every lipid-association list;
#: calling them "phospholipids" or leaving them in "uncharacterised" would both
#: be wrong, and leaving them unlabelled is how a carotenoid ends up quoted as a
#: plasmalogen.
CAROTENOID_NAMES = {
    "Lutein", "beta-Cryptoxanthin", "Cucurbitaxanthin A", "Zeaxanthin",
    "Astaxanthin", "beta-Carotene", "alpha-Carotene", "Lycopene",
    "Capsanthin", "Capsorubin", "Violaxanthin", "Neoxanthin", "Antheraxanthin",
    "(5R,5'R,6S,8'R)-Luteochrome", "3-Hydroxy-b,e-caroten-3'-one",
    "Ganoderiol H", "Triptohypol F", "Curcumin III",
}
CAROTENOID_RE = re.compile(r"caroten|xanthin|luteo|retinol|tocopherol", re.I)

#: Plant / xenobiotic small molecules.  Not biological signals for this cohort;
#: grouped explicitly so they cannot inflate a lipid or amino-acid count.
XENOBIOTIC_NAMES = {
    "Nicotine", "Cotinine", "Caffeine", "Paraxanthine", "Theobromine",
    "Cyclopassifloic acid E", "Ceanothine D", "Metalaxyl", "(Â±)-Metalaxyl",
    "(±)-Metalaxyl",
}
XENOBIOTIC_RE = re.compile(r"passifloic|ceanothin|metalaxyl", re.I)


def classify(name: str) -> str:
    """Chemical class of one MS2 name (see ``CLASS_RULES``/name sets)."""
    if name in AA_NAMES:
        return "Amino acid"
    if name in NUCLEOTIDE_NAMES:
        return "Nucleobase/nucleoside"
    if name in BILE_ACID_NAMES:
        return "Bile acid"
    if name in FFA_NAMES:
        return "Fatty acid / oxylipin"
    if name in CAROTENOID_NAMES or CAROTENOID_RE.search(name):
        return "Carotenoid / terpenoid"
    if name in XENOBIOTIC_NAMES or XENOBIOTIC_RE.search(name):
        return "Xenobiotic / plant-derived"
    for pat, cls in CLASS_RULES:
        if re.search(pat, name):
            return cls
    if re.search(r"indol", name, flags=re.I):
        return "Indole"
    if re.search(r"sulfate$", name, flags=re.I):
        return "Sulfate conjugate"
    if re.search(r"glucuron", name, flags=re.I):
        return "Glucuronide conjugate"
    if re.search(r"^(D-)?(Glucose|Fructose|Ribose|Xylose|Arabinose|Mannose|"
                 r"Galactose|Sucrose|Lactose|Maltose|Trehalose|Cellobiose|"
                 r"Raffinose|Gulose|Ribitol|Xylitol)", name, flags=re.I):
        return "Sugar / polyol"
    return "Other/uncharacterised (name only)"


def coverage_table(ann: pd.DataFrame) -> pd.DataFrame:
    """Per-class counts of the annotated panel, split by mode and by level.

    The whole point of the table is that the counts are *measured*, not
    asserted: every row can be regenerated by re-running ``classify``.
    """
    rows = []
    bio = ann[~ann["is_is"]]
    for cls, g in bio.groupby("chemical_class", observed=True):
        rows.append({
            "chemical_class": cls,
            "is_lipid": cls in LIPID_CLASSES,
            "n_features_total": len(g),
            "n_unique_names": g["name"].nunique(),
            "n_POS": int((g["mode"] == "POS").sum()),
            "n_NEG": int((g["mode"] == "NEG").sum()),
            "n_level_Bii": int((g["level"] == "B(ii)").sum()),
            "n_level_Biii": int((g["level"] == "B(iii)").sum()),
            "n_score_ge_080": int((g["ms2_score"] >= 0.80).sum()),
            "example_names": "; ".join(sorted(g["name"].unique())[:4]),
        })
    t = pd.DataFrame(rows).sort_values(["is_lipid", "n_features_total"],
                                       ascending=[False, False])
    return t.reset_index(drop=True)


# ---------------------------------------------------------------- matrices
def matrix(mode: str, transform: str = "clr", drop_is: bool = True,
           min_prevalence: float = 0.0) -> pd.DataFrame:
    """Analysis matrix for one mode.

    ``transform``
        ``"clr"``      centred log-ratio on raw MS1 intensities (primary; C9
                       requires a compositional transform and CLR is the only
                       one that removes the total-intensity axis -- see the
                       normalisation comparison in the memo)
        ``"quantile"`` log2(x+pseudo) then quantile normalisation, i.e.
                       ``io.read_metabolites`` (sensitivity)
        ``"median"``   log2(x+pseudo) then median normalisation (sensitivity)
        ``"log2"``     log2(x+pseudo) only (sensitivity)
    ``drop_is`` removes the internal-standard columns from the returned frame
    but never from the matrix computation, so the CLR geometry is unchanged.
    """
    inten = io.metabolite_intensities(mode)
    ann = feature_table(mode)
    if min_prevalence > 0:
        keep = (inten > 0).mean(axis=0) > min_prevalence
        inten = inten.loc[:, keep]
        ann = ann.loc[keep]
    x = inten.to_numpy(dtype=float)
    if transform == "clr":
        out = pstats.clr(pd.DataFrame(x, index=inten.index, columns=inten.columns))
    elif transform == "quantile":
        out = io.read_metabolites(mode)[list(inten.columns)]
    elif transform == "median":
        pseudo = x[x > 0].min() / 2
        lg = np.log2(x + pseudo)
        out = pd.DataFrame(lg - np.median(lg, axis=1, keepdims=True) + np.median(lg),
                           index=inten.index, columns=inten.columns)
    elif transform == "log2":
        pseudo = x[x > 0].min() / 2
        out = pd.DataFrame(np.log2(x + pseudo), index=inten.index, columns=inten.columns)
    else:
        raise ValueError(f"unknown transform {transform!r}")
    out.attrs["transform"] = transform
    if drop_is:
        out = out.loc[:, ~ann["is_is"].to_numpy()]
    return out


def design() -> pd.DataFrame:
    """Analysis design: group labels, continuous wetness score, covariates."""
    md = io.read_metadata()
    S = io.analysis_samples()
    d = pd.DataFrame({
        "SampleID": S,
        "Group1": md.loc[S, "Group1"].astype(str).to_numpy(),
        "Group2": md.loc[S, "Group2"].astype(str).to_numpy(),
        "four_cell": md.loc[S, "four_cell"].astype(str).to_numpy(),
        "Gender": md.loc[S, "Gender"].astype(float).to_numpy(),
        "Age": md.loc[S, "Age"].astype(float).to_numpy(),
        "BMI": md.loc[S, "BMI"].astype(float).to_numpy(),
        "Shi_score": md.loc[S, "Shi_score"].astype(float).to_numpy(),
        "ALT": md.loc[S, "ALT"].astype(float).to_numpy(),
        "AST": md.loc[S, "AST"].astype(float).to_numpy(),
        "AST_ALT": md.loc[S, "AST_ALT"].astype(float).to_numpy(),
        "GGT": md.loc[S, "GGT"].astype(float).to_numpy(),
        "TBA": md.loc[S, "TBA"].astype(float).to_numpy(),
        "ALB": md.loc[S, "ALB"].astype(float).to_numpy(),
        "GLU": md.loc[S, "GLU"].astype(float).to_numpy(),
        "UA": md.loc[S, "UA"].astype(float).to_numpy(),
        "Cr": md.loc[S, "Cr"].astype(float).to_numpy(),
        "CRP": md.loc[S, "CRP"].astype(float).to_numpy(),
        "TC": md.loc[S, "TC"].astype(float).to_numpy(),
        "TG": md.loc[S, "TG"].astype(float).to_numpy(),
        "LDLC": md.loc[S, "LDLC"].astype(float).to_numpy(),
        "HDLC": md.loc[S, "HDLC"].astype(float).to_numpy(),
    }).set_index("SampleID")
    return d


# ---------------------------------------------------------------- effect sizes
def two_group_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon p + Hodges-Lehmann shift + Hedges g for ``a`` vs ``b``.

    ``stats.wilcoxon_effects`` boots a CI for the HL shift; with 829 features
    x 2 contrasts that bootstrap dominates the runtime and adds nothing the EDA
    needs, so the point estimate is computed directly (it is exact, not
    sampled) and the FDR-relevant p-value is unchanged.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(n_a=len(a), n_b=len(b), p_value=np.nan,
                    hl_shift=np.nan, hedges_g=np.nan)
    p = float(sps.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    hl = float(np.median((a[:, None] - b[None, :]).ravel()))
    return dict(n_a=len(a), n_b=len(b), p_value=p, hl_shift=hl,
                hedges_g=pstats.hedges_g(a, b))


def correlate(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho/p with NaNs dropped pairwise."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan, np.nan
    r = sps.spearmanr(x[m], y[m])
    return float(r.statistic), float(r.pvalue)
