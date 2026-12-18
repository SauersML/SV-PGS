"""The diseases, measured traits and laboratory values of the study: which codes, drugs, units and limits make each of them, checked by hand."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence, TypeVar

MIN_DISEASE_OCCURRENCES = 2
# Cases and controls alike need this many distinct condition dates of any kind, so no one is a control only for having no
# record. The pre-landmark depth, a covariate of every disease fit, counts the condition dates up to EHR_DEPTH_LANDMARK_DAYS
# after the first observation-period start that a control can have, so no date with a diagnosis, control-exclusion or
# procedure code of the disease: a case of the first year does not get a larger value for it.
# Chosen by hand, until this replaces it: latent-class EHR evidence model.
EHR_DEPTH_LANDMARK_DAYS = 365


@dataclass(frozen=True, slots=True)
class MedicationClass:
    """A drug class; ATC class codes are expanded through concept_ancestor to
    every RxNorm and RxNorm Extension drug in drug_exposure."""

    name: str
    atc_codes: tuple[str, ...]


# Statins and statin combinations, ezetimibe, PCSK9 inhibitors (evolocumab,
# alirocumab), bempedoic acid and inclisiran: the drugs the LDL/0.7 and total
# cholesterol/0.8 conventions are about. Fibrates, niacin and omega-3 (elsewhere in C10) barely move LDL.
LDL_LOWERING = MedicationClass(
    "LDL-lowering therapy",
    ("C10AA", "C10BA", "C10BX", "C10AX09", "C10AX13", "C10AX14", "C10AX15", "C10AX16"),
)
ANTIHYPERTENSIVE = MedicationClass("blood-pressure-lowering therapy", ("C02", "C03", "C07", "C08", "C09"))
GLUCOSE_LOWERING = MedicationClass("glucose-lowering therapy", ("A10",))
# GLP-1 analogues and tirzepatide (A10BX16) are the dominant weight-loss drugs
# and are classed under A10, not A08.
WEIGHT_LOWERING = MedicationClass("weight-lowering therapy", ("A08", "A10BJ", "A10BX16"))
HEART_RATE_LOWERING = MedicationClass(
    "heart-rate-lowering therapy",
    ("C07", "C08D", "C01EB17", "C01AA"),
)


@dataclass(frozen=True, slots=True)
class LabCriterion:
    """A laboratory case criterion.

    A person meets it with at least two retained measurement occasions on the
    qualifying side of ``threshold`` (at or above it, or below it), the first
    and last at least ``minimum_span_days`` apart; any single qualifying
    occasion removes the person from the controls. Occasions are the
    measurement's own retained person-days (measurement_sql),
    read through its value formula (eGFR from the day's creatinine), treated
    or not. A formula whose value needs a sex at birth the person lacks gives
    each occasion a value under either sex: the occasion meets the criterion
    when both do and removes the person from the controls when either does
    (lab_criterion_evidence).

    ``plausible_range`` bounds the canonical value of a row the criterion may
    count. It is a hand-set rule of the disease definitions, kept until their
    measurement model replaces it with an explicit unit-confusion component;
    the quantitative traits have no range, their
    gross errors getting a noise size of their own.
    """

    measurement: str
    qualifies_at_or_above: bool
    threshold: float
    minimum_span_days: int
    plausible_range: tuple[float, float]

    def __post_init__(self) -> None:
        if self.minimum_span_days < 0:
            raise ValueError(f"{self.measurement}: minimum_span_days must be non-negative")
        low, high = self.plausible_range
        if not 0.0 < low < high:
            raise ValueError(f"{self.measurement}: the plausible range must be positive and non-empty")


@dataclass(frozen=True, slots=True)
class DiseaseDefinition:
    """A binary disease: case and control rules over EHR codes, drugs, procedures and labs.

    Diagnosis codes are the SNOMED roots in ``case_snomed_codes`` and their
    concept_ancestor descendants. A person is a case with, at an age of at least
    ``minimum_case_age_years`` and of ``required_sex`` when set, any of:
    diagnoses on at least MIN_DISEASE_OCCURRENCES distinct dates; a diagnosis
    on one date plus ``case_medication`` on at least
    ``case_medication_minimum_dates`` distinct dates; a ``case_procedure``
    record; or a met ``lab_criteria`` entry. A control has none of these, no
    ``control_exclusion`` code, no ``control_exclusion_medication``, no
    qualifying lab occasion, and is at least ``minimum_control_age_years`` old
    at the end of observation. ``ambiguous`` codes remove a person from both.
    """

    canonical_name: str
    aliases: tuple[str, ...]
    description: str
    case_snomed_codes: tuple[str, ...]
    control_exclusion_snomed_codes: tuple[str, ...] = ()
    ambiguous_snomed_codes: tuple[str, ...] = ()
    case_medication: MedicationClass | None = None
    case_medication_minimum_dates: int = 1
    control_exclusion_medication: MedicationClass | None = None
    case_procedure_snomed_codes: tuple[str, ...] = ()
    # CPT-4 procedure roots beside the SNOMED ones: US EHRs code most procedures in CPT-4, whose concepts are not
    # SNOMED descendants in concept_ancestor, so a SNOMED root alone never sees a CPT-coded cataract extraction or stent.
    case_procedure_cpt4_codes: tuple[str, ...] = ()
    lab_criteria: tuple[LabCriterion, ...] = ()
    # "female" or "male" (sex at birth); None admits everyone.
    required_sex: str | None = None
    minimum_case_age_years: float = 0.0
    minimum_control_age_years: float = 0.0

    def __post_init__(self) -> None:
        if not self.case_snomed_codes:
            raise ValueError(f"{self.canonical_name}: a disease needs diagnosis codes")
        if self.case_medication_minimum_dates < 1:
            raise ValueError(f"{self.canonical_name}: case_medication_minimum_dates must be at least 1")
        if self.required_sex not in (None, "female", "male"):
            raise ValueError(f"{self.canonical_name}: required_sex must be 'female', 'male' or None")


# Glucose-lowering drugs other than metformin (biguanides, A10BA), which is also
# given for prediabetes and polycystic ovary syndrome.
NON_METFORMIN_GLUCOSE_LOWERING = MedicationClass(
    "non-metformin glucose-lowering therapy",
    ("A10A", "A10BB", "A10BD", "A10BF", "A10BG", "A10BH", "A10BJ", "A10BK", "A10BX"),
)
# Class I and III antiarrhythmics and digitalis glycosides. Anticoagulants are
# left out: they have other indications (venous thromboembolism, valves).
RATE_OR_RHYTHM_CONTROL = MedicationClass("rate or rhythm control", ("C01B", "C01AA"))
LEVOTHYROXINE = MedicationClass("levothyroxine", ("H03AA01",))
THYROID_PREPARATIONS = MedicationClass("thyroid preparations", ("H03A",))
# Long-acting muscarinic antagonists (tiotropium, aclidinium, glycopyrronium,
# umeclidinium, revefenacin), alone or with a long-acting beta agonist (with or
# without an inhaled corticosteroid); short-acting ipratropium is left out.
LONG_ACTING_ANTIMUSCARINIC = MedicationClass(
    "long-acting antimuscarinic, alone or with a long-acting beta agonist",
    (
        "R03BB04", "R03BB05", "R03BB06", "R03BB07", "R03BB08",
        "R03AL03", "R03AL04", "R03AL05", "R03AL06", "R03AL07", "R03AL08", "R03AL09", "R03AL10", "R03AL11",
        "R03AL12",
    ),
)
ANTIDEPRESSANTS = MedicationClass("antidepressants", ("N06A",))
URATE_LOWERING_OR_COLCHICINE = MedicationClass(
    "urate-lowering therapy or colchicine", ("M04AA", "M04AB", "M04AC01")
)
ANTIGOUT = MedicationClass("antigout preparations", ("M04A",))
# Topical antipsoriatics (calcipotriol and other vitamin D analogues), systemic
# antipsoriatics (acitretin), and interleukin and TNF-alpha inhibitors; one
# psoriasis diagnosis must accompany them.
PSORIASIS_THERAPY = MedicationClass("psoriasis-specific therapy", ("D05AX", "D05B", "L04AC", "L04AB"))
# The antihypertensives whose main use is hypertension: thiazide and
# thiazide-like diuretics, alone or with a potassium-sparing agent or a beta
# blocker, dihydropyridine calcium channel blockers and renin-angiotensin
# system agents, the first-line classes of the 2017 ACC/AHA guideline (Whelton
# et al. 2018, Hypertension 71:e13). Beta blockers alone, non-dihydropyridine
# calcium channel blockers, loop diuretics, aldosterone antagonists and C02 are
# left out: they also treat atrial fibrillation, angina, heart failure, edema,
# benign prostatic hyperplasia (alpha blockers), pulmonary arterial
# hypertension (C02KX), migraine and tremor. Renin-angiotensin agents also
# treat heart failure (sacubitril/valsartan, C09DX04, comes with C09) and
# diabetic kidney disease, but beside a hypertension code they are its
# first-line treatment.
FIRST_LINE_ANTIHYPERTENSIVE = MedicationClass(
    "first-line antihypertensive therapy", ("C03A", "C03BA", "C03EA", "C07B", "C08CA", "C09")
)
# Organic nitrates and ranolazine, the drugs for angina. Nitrates also treat
# heart failure and esophageal spasm, and a chest-pain rule-out gets one dose,
# so they do not confirm a single coronary code; they only exclude controls.
ANTIANGINAL = MedicationClass("antianginal therapy", ("C01DA", "C01EB18"))
# Asthma controllers: inhaled corticosteroids, alone or combined with a beta
# agonist (R03AK), leukotriene receptor antagonists, and the anti-IgE, anti-IL-5
# and anti-TSLP antibodies (omalizumab, reslizumab, mepolizumab, benralizumab,
# tezepelumab, depemokimab). Short-acting beta agonists, anticholinergics and
# roflumilast are left out: they also treat acute bronchitis and COPD.
ASTHMA_CONTROLLER = MedicationClass(
    "asthma controller therapy",
    ("R03BA", "R03AK", "R03DC", "R03DX05", "R03DX08", "R03DX09", "R03DX10", "R03DX11", "R03DX12"),
)
OBSTRUCTIVE_AIRWAY_DRUGS = MedicationClass("drugs for obstructive airway diseases", ("R03",))
LIPID_MODIFYING = MedicationClass("lipid-modifying agents", ("C10",))
# The drugs licensed for Alzheimer's disease: the anticholinesterases
# (donepezil, rivastigmine, galantamine, alone or with memantine), memantine,
# and the anti-amyloid antibodies aducanumab, lecanemab and donanemab.
# Rivastigmine also treats Parkinson's disease dementia, and the
# anticholinesterases are given off-label in other dementias, but beside an
# Alzheimer's code they are its treatment. Ginkgo folium (N06DX02), a
# supplement, and the unlicensed blarcamesine and hydromethylthionine are left
# out.
ALZHEIMERS_THERAPY = MedicationClass(
    "Alzheimer's disease therapy", ("N06DA", "N06DX01", "N06DX03", "N06DX04", "N06DX05")
)
ANTI_DEMENTIA = MedicationClass("anti-dementia drugs", ("N06D",))

def _screen_disease(name: str, *snomed_codes: str, label: str | None = None, sex: str | None = None) -> DiseaseDefinition:
    """A disease of the wide screen: a case has its diagnosis codes on two or more dates, a control has none."""
    label = label or name.replace("_", " ").capitalize()
    return DiseaseDefinition(name, (), f"{label} from EHR diagnoses (screen definition).", snomed_codes, required_sex=sex)


# The disease panel, 15 diseases: ten over 9 organ systems, chosen by power and phenotype quality, never by SV biology, and
# five of the study's abstract, hypertension and four of the ten clinical scores of Lennon et al. 2024 (Nat Med 30:480).
# SNOMED and ATC codes were checked against the SNOMED CT International release of 2025-02-01, the HL7 terminology server
# tx.fhir.org (the five; it carries the US Extension's 1000119-namespace codes) and the WHO ATC index. Alzheimer's disease,
# after the panel, is no part of it but the outcome of the APOE locus's regional score.
# 160, 6.5, 60, 90, 30: JNC 7 stage 2 hypertension (systolic >= 160 mmHg; Chobanian et al. 2003, JAMA 289:2560); NCEP ATP III high LDL cholesterol (>= 160
# mg/dL; Circulation 2002, 106:3143); ADA Standards of Care (HbA1c >= 6.5%); KDIGO 2012 CKD (GFR < 60 or ACR >= 30 mg/g for > 90 days).
# 50, 300, 1500, 3, 20, 0.2, 0.1, 30000: chosen by hand, kept on the lab-criterion path only: the disease measurement model replaces it with a learned
# unit-confusion component.
# 40, 50, 65: chosen by hand, until this replaces it: latent-class EHR evidence model.
DISEASE_DEFINITIONS: tuple[DiseaseDefinition, ...] = (
    DiseaseDefinition(
        canonical_name="hypertension",
        aliases=("htn", "high_blood_pressure", "essential_hypertension", "primary_hypertension"),
        description=(
            "Essential hypertension from EHR diagnoses, first-line antihypertensives and repeated systolic "
            "readings of 160 mmHg or more."
        ),
        # Hypertensive disorder, and hypertensive heart and renal disease, which
        # SNOMED files under "Hypertensive complication" instead (ICD-10 I11-I13).
        case_snomed_codes=("38341003", "64715009", "38481006"),
        # Controls exclude elevated readings without a hypertension diagnosis
        # (ICD-10 R03.0) and increased-blood-pressure findings, ACC/AHA stages 1
        # and 2 included.
        control_exclusion_snomed_codes=("24184005", "371622005"),
        # Ambiguous for both groups:
        # - every hypertension code in an obstetric context (hypertension in the
        #   obstetric context; complicating pregnancy, childbirth and the
        #   puerperium; maternal hypertension; eclampsia; hypertensive heart and
        #   renal disease in an obstetric context; pre-existing hypertensive CKD in
        #   pregnancy). SNOMED does not separate chronic from pregnancy-induced
        #   hypertension there (it files "Chronic hypertension complicating
        #   pregnancy" under "Pregnancy-induced hypertension"), so gestational
        #   hypertension and pre-eclampsia cannot be told apart from it;
        # - secondary hypertension, with hypertension due to dialysis-treated
        #   end-stage renal disease and to congenital adrenal hyperplasia, which
        #   SNOMED does not file under it;
        # - elevations that are not sustained hypertension: white-coat ("due to
        #   being in a clinical environment"), transient and postoperative.
        ambiguous_snomed_codes=(
            "367390009", "198941007", "288250001", "15938005", "79355007", "73030000", "118781000119108",
            "31992008", "704667004", "1204139007",
            "697930002", "52698002", "5501000119106",
        ),
        case_medication=FIRST_LINE_ANTIHYPERTENSIVE,
        # Any blood-pressure-lowering drug, whatever it was given for, excludes
        # a control: it masks the readings that would show hypertension.
        control_exclusion_medication=ANTIHYPERTENSIVE,
        # Two systolic readings of at least 160 mmHg on different days, JNC 7
        # stage 2 (Chobanian et al. 2003, JAMA 289:2560). The 140 of JNC 7 and
        # ESC/ESH bounds the mean of readings over two or more visits, but a lab
        # criterion counts any two occasions: among the dozens of readings an
        # EHR holds, with a visit-to-visit SD near 10 mmHg, two at 140 or more
        # are common in normotensive people, and the single reading at 140 that
        # removes a person from the controls would remove most people. Treated
        # readings count as measured (on treatment they are, if anything, low);
        # readings of an inpatient or emergency stay, of a pregnancy and before
        # 18 never count, since the systolic blood pressure trait drops them.
        lab_criteria=(LabCriterion("systolic_blood_pressure", True, 160.0, 1, plausible_range=(50.0, 300.0)),),
    ),
    DiseaseDefinition(
        canonical_name="coronary_artery_disease",
        aliases=("cad", "chd", "coronary_heart_disease", "coronary artery disease", "ischemic_heart_disease"),
        description=(
            "Coronary artery disease from EHR diagnoses of coronary atherosclerosis or ischemic heart disease "
            "(myocardial infarction, angina) and coronary revascularization."
        ),
        # Coronary arteriosclerosis (ICD-10 I25.1), which SNOMED does not file
        # under ischemic heart disease, and ischemic heart disease (I20-I25:
        # myocardial infarction, angina, acute coronary syndrome, chronic
        # ischemic heart disease).
        case_snomed_codes=("53741008", "414545008"),
        # Controls exclude any disorder of a coronary artery (stenosis,
        # occlusion, spasm, aneurysm, dissection, anomalies).
        control_exclusion_snomed_codes=("414024009",),
        # Ischemia without obstructive coronary atherosclerosis is ambiguous for
        # both groups: Prinzmetal angina, silent coronary vasospastic disease,
        # coronary microvascular dysfunction, myocardial infarction with
        # non-obstructive coronary arteries, and type 2 myocardial infarction
        # (demand ischemia; Fourth Universal Definition).
        ambiguous_snomed_codes=("87343002", "703214003", "697976003", "879955009", "16837681000119104"),
        control_exclusion_medication=ANTIANGINAL,
        # Coronary artery bypass grafting (off-pump and minimally invasive
        # direct bypass are filed apart from it), percutaneous coronary
        # intervention, and coronary angioplasty and stent placement, which
        # SNOMED does not file under percutaneous coronary intervention.
        case_procedure_snomed_codes=("232717009", "418824004", "419132001", "415070008", "41339005", "36969009"),
        # The same procedures in CPT-4 (AMA CPT 2024): coronary bypass with venous grafts (33510-33516), combined
        # arterial-venous grafts (33517-33523) and arterial grafts (33533-33536); percutaneous coronary angioplasty,
        # atherectomy, stenting and their additional-vessel and recanalization codes (92920-92944), and the codes they
        # replaced in 2013 (92980-92982, 92984, 92995, 92996), which older EHR records carry.
        case_procedure_cpt4_codes=(
            "33510", "33511", "33512", "33513", "33514", "33516", "33517", "33518", "33519", "33521", "33522", "33523",
            "33533", "33534", "33535", "33536",
            "92920", "92921", "92924", "92925", "92928", "92929", "92933", "92934", "92937", "92938", "92941", "92943",
            "92944", "92980", "92981", "92982", "92984", "92995", "92996",
        ),
    ),
    DiseaseDefinition(
        canonical_name="asthma",
        aliases=("bronchial_asthma",),
        description="Asthma from EHR diagnoses and repeated asthma controller therapy.",
        case_snomed_codes=("195967001",),
        # COPD (emphysema included) and chronic bronchitis are ambiguous for
        # both groups: in an adult with fixed airflow obstruction the two
        # diseases are coded interchangeably, and SNOMED files asthma-COPD
        # overlap under both. The copd definition counts a person with both
        # codes as a COPD case; this one leaves them out.
        ambiguous_snomed_codes=("13645005", "63480004"),
        case_medication=ASTHMA_CONTROLLER,
        # A controller on two dates, a repeat prescription rather than one trial
        # course for a post-viral cough.
        case_medication_minimum_dates=2,
        # Any obstructive-airway drug, a rescue inhaler included, excludes a
        # control: mild asthma is often treated with a short-acting beta
        # agonist alone.
        control_exclusion_medication=OBSTRUCTIVE_AIRWAY_DRUGS,
    ),
    DiseaseDefinition(
        canonical_name="hyperlipidemia",
        aliases=("high_cholesterol", "hypercholesterolemia", "hld"),
        description=(
            "Hyperlipidemia (hypercholesterolemia, mixed hyperlipidemia or hypertriglyceridemia) from EHR "
            "diagnoses, LDL-lowering therapy and repeated LDL cholesterol of 160 mg/dL or more."
        ),
        case_snomed_codes=("55822004",),
        # Controls exclude raised serum lipid and LDL findings,
        # hyperlipoproteinemia (lipoprotein(a), Fredrickson types III-V) and any
        # dyslipidemia.
        control_exclusion_snomed_codes=("166816003", "445445006", "3744001", "370992007"),
        # Hyperalphalipoproteinemia (raised HDL), which SNOMED files under
        # hypercholesterolemia, is ambiguous for both groups.
        ambiguous_snomed_codes=("238080004",),
        case_medication=LDL_LOWERING,
        control_exclusion_medication=LIPID_MODIFYING,
        # LDL cholesterol of at least 160 mg/dL on two dates: NCEP ATP III's
        # "high" (Circulation 2002, 106:3143), from which the 2018 AHA/ACC
        # guideline (Grundy et al. 2019, Circulation 139:e1082) counts primary
        # hypercholesterolemia. Within-person LDL varies far less than blood
        # pressure, so two such occasions mark a high level. Treated values count
        # as measured: on LDL-lowering therapy a value this high is stronger
        # evidence still.
        lab_criteria=(LabCriterion("ldl_cholesterol", True, 160.0, 1, plausible_range=(1.0, 1500.0)),),
    ),
    DiseaseDefinition(
        canonical_name="breast_cancer",
        aliases=("breast cancer", "breast_carcinoma"),
        description="Invasive breast cancer in women from EHR diagnoses; controls are women aged 40 and over.",
        case_snomed_codes=("254837009",),
        # Carcinoma in situ alone is neither a case nor a control.
        control_exclusion_snomed_codes=("189336000",),
        # Breast malignancies that are not breast carcinoma are ambiguous for
        # both groups: melanoma, sarcoma, lymphoma and malignant phyllodes
        # tumor of the breast, and hereditary breast and ovarian cancer
        # syndrome, filed under breast cancer although unaffected carriers are
        # coded with it too.
        ambiguous_snomed_codes=("188050009", "278050001", "278052009", "254844000", "718220008"),
        required_sex="female",
        # USPSTF (2024) screening mammography starts at 40.
        minimum_control_age_years=40.0,
    ),
    DiseaseDefinition(
        canonical_name="type2_diabetes",
        aliases=("t2d", "type_2_diabetes", "type 2 diabetes", "diabetes_type_2", "t2dm"),
        description="Type 2 diabetes mellitus from EHR diagnoses, non-metformin therapy and HbA1c.",
        case_snomed_codes=("44054006",),
        # Controls exclude any diabetes mellitus (gestational included) and any
        # glucose-lowering drug; type 1 diabetes is ambiguous for both groups.
        control_exclusion_snomed_codes=("73211009", "11687002"),
        ambiguous_snomed_codes=("46635009",),
        case_medication=NON_METFORMIN_GLUCOSE_LOWERING,
        control_exclusion_medication=GLUCOSE_LOWERING,
        # HbA1c >= 6.5% confirmed by a second test on another date, the ADA
        # diagnostic criterion (Standards of Care in Diabetes, section 2). Only
        # people without a diabetes code or drug reach it, since the HbA1c trait
        # drops everyone else's values.
        lab_criteria=(LabCriterion("hemoglobin_a1c", True, 6.5, 1, plausible_range=(3.0, 20.0)),),
    ),
    DiseaseDefinition(
        canonical_name="atrial_fibrillation",
        aliases=("af", "afib", "a_fib", "atrial fibrillation"),
        description="Atrial fibrillation or flutter from EHR diagnoses and rate or rhythm control.",
        case_snomed_codes=("49436004", "5370000"),
        case_medication=RATE_OR_RHYTHM_CONTROL,
    ),
    DiseaseDefinition(
        canonical_name="hypothyroidism",
        aliases=("underactive_thyroid", "primary_hypothyroidism"),
        description="Hypothyroidism from EHR diagnoses and repeated levothyroxine.",
        case_snomed_codes=("40930008",),
        # Post-operative, iatrogenic, post-radioiodine and congenital
        # hypothyroidism, thyroid cancer and hyperthyroidism (whose treatment
        # causes hypothyroidism) are ambiguous for both groups.
        ambiguous_snomed_codes=("27059002", "88273006", "40539002", "190268003", "363478007", "34486009"),
        case_medication=LEVOTHYROXINE,
        case_medication_minimum_dates=2,
        control_exclusion_medication=THYROID_PREPARATIONS,
    ),
    DiseaseDefinition(
        canonical_name="copd",
        aliases=("chronic_obstructive_pulmonary_disease", "chronic obstructive pulmonary disease"),
        description="COPD from EHR diagnoses and long-acting antimuscarinics, age 40 and over.",
        case_snomed_codes=("13645005",),
        # Controls exclude asthma too: no obstructive lung disease code.
        control_exclusion_snomed_codes=("195967001",),
        case_medication=LONG_ACTING_ANTIMUSCARINIC,
        # The GOLD report considers a COPD diagnosis from age 40.
        minimum_case_age_years=40.0,
        minimum_control_age_years=40.0,
    ),
    DiseaseDefinition(
        canonical_name="depression",
        aliases=("major_depression", "major depressive disorder", "mdd"),
        description="Major depressive disorder from EHR diagnoses and antidepressants.",
        case_snomed_codes=("370143000",),
        # Controls exclude any depressive disorder and antidepressant use;
        # bipolar disorder, schizophrenia and schizoaffective disorder are
        # ambiguous for both groups.
        control_exclusion_snomed_codes=("35489007",),
        ambiguous_snomed_codes=("13746004", "58214004", "68890003"),
        case_medication=ANTIDEPRESSANTS,
        control_exclusion_medication=ANTIDEPRESSANTS,
    ),
    DiseaseDefinition(
        canonical_name="gout",
        aliases=("gouty_arthritis",),
        description="Gout from EHR diagnoses and urate-lowering therapy or colchicine.",
        case_snomed_codes=("90560007",),
        case_medication=URATE_LOWERING_OR_COLCHICINE,
        control_exclusion_medication=ANTIGOUT,
    ),
    DiseaseDefinition(
        canonical_name="cataract",
        aliases=("age_related_cataract", "senile_cataract"),
        description="Age-related cataract from EHR diagnoses and cataract extraction.",
        case_snomed_codes=("193570009",),
        # Congenital, traumatic, corticosteroid-induced and diabetic cataract
        # are not age-related and are ambiguous for both groups.
        ambiguous_snomed_codes=("79410001", "34361001", "404647000", "43959009"),
        case_procedure_snomed_codes=("54885007",),
        # Cataract extraction in CPT-4 (AMA CPT 2024): removal of lens material (66840-66940), intracapsular (66983) and
        # extracapsular extraction with lens insertion (66982, 66984), and with endocyclophotocoagulation or a drainage
        # device (66987, 66988, 66989, 66991).
        case_procedure_cpt4_codes=(
            "66840", "66850", "66852", "66920", "66930", "66940", "66982", "66983", "66984", "66987", "66988", "66989", "66991",
        ),
    ),
    DiseaseDefinition(
        canonical_name="chronic_kidney_disease",
        aliases=("ckd", "chronic kidney disease"),
        description=(
            "Chronic kidney disease stage 3-5 from repeated reduced eGFR or albuminuria at least 90 "
            "days apart (KDIGO) or EHR diagnoses of CKD stage 3-5 or end-stage renal disease."
        ),
        case_snomed_codes=("433144002", "431857002", "433146000", "46177005"),
        # Controls exclude any chronic kidney disease code, staged or not; the
        # eGFR and albuminuria values of an inpatient or emergency stay (acute
        # kidney injury) never count, since the measurements drop them.
        control_exclusion_snomed_codes=("709044004",),
        # KDIGO 2012 (Kidney Int Suppl 3:1): GFR < 60 mL/min/1.73m2 or ACR >= 30
        # mg/g, present for more than 3 months.
        lab_criteria=(
            # Serum creatinine in mg/dL for eGFR; the albumin/creatinine ratio in mg/g.
            LabCriterion("egfr_ckd_epi_2021", False, 60.0, 90, plausible_range=(0.2, 20.0)),
            LabCriterion("urine_albumin_creatinine_ratio", True, 30.0, 90, plausible_range=(0.1, 30000.0)),
        ),
    ),
    DiseaseDefinition(
        canonical_name="psoriasis",
        aliases=("psoriatic_disease",),
        description="Psoriasis or psoriatic arthritis from EHR diagnoses and psoriasis-specific therapy.",
        case_snomed_codes=("9014002", "156370009"),
        case_medication=PSORIASIS_THERAPY,
    ),
    DiseaseDefinition(
        canonical_name="prostate_cancer",
        aliases=("prostate cancer", "prostate_carcinoma"),
        description="Invasive prostate cancer in men from EHR diagnoses; controls are men aged 50 and over.",
        case_snomed_codes=("399068003",),
        # Carcinoma in situ alone is neither a case nor a control.
        control_exclusion_snomed_codes=("92691004",),
        required_sex="male",
        minimum_control_age_years=50.0,
    ),
    DiseaseDefinition(
        canonical_name="alzheimers_disease",
        aliases=("alzheimers", "alzheimer_disease", "alzheimer's disease"),
        description=(
            "Alzheimer's disease from EHR diagnoses and Alzheimer's therapy; controls are aged 65 and over with no "
            "dementia, cognitive decline, memory impairment or anti-dementia drug."
        ),
        # Alzheimer's disease, early and late onset, familial and autosomal
        # dominant (APP, PSEN1, PSEN2), atypical (focal, non-amnestic,
        # logopenic) and mixed Alzheimer's and vascular dementia, which SNOMED
        # files under it.
        case_snomed_codes=("26929004",),
        # Controls exclude every dementia (unspecified, vascular, Lewy body,
        # frontotemporal and the rest), mild neurocognitive disorder (mild
        # cognitive impairment), age-related cognitive decline and memory
        # impairment: EHRs often code Alzheimer's disease as an unspecified
        # dementia, and a memory complaint or a cognitive decline is often the
        # record of a dementia not yet diagnosed. Another dementia's code does
        # not remove a case: mixed pathology is the rule in late-life dementia,
        # and one patient's dementia is coded several ways over the years.
        control_exclusion_snomed_codes=("52448006", "386805003", "102891000", "386807006"),
        # Down syndrome is ambiguous for both groups: nearly every adult with it
        # develops Alzheimer's disease, from the third copy of APP on
        # chromosome 21 rather than the late-onset disease's risk alleles.
        ambiguous_snomed_codes=("41040004",),
        case_medication=ALZHEIMERS_THERAPY,
        control_exclusion_medication=ANTI_DEMENTIA,
        # Late-onset Alzheimer's disease begins at 65 or later, the conventional
        # boundary; a younger control has not lived through most of its risk.
        minimum_control_age_years=65.0,
    ),
    # --- The wide SV-gain screen's diseases (benchmarks/bench_real/FASTPGS_SCREEN_PRESPEC.txt), not the panel's.
    # The codes and their displays, given where they differ from the disease's name, were read on tx.fhir.org
    # (SNOMED CT International 2025-02-01) on 2026-10-22.
    _screen_disease("gastroesophageal_reflux_disease", "235595009"),
    _screen_disease("osteoarthritis", "396275006"),
    _screen_disease("migraine", "37796009"),
    _screen_disease("anxiety_disorder", "197480006"),
    _screen_disease("obstructive_sleep_apnea", "78275009"),  # Obstructive sleep apnea syndrome
    _screen_disease("allergic_rhinitis", "61582004"),
    _screen_disease("benign_prostatic_hyperplasia", "266569009", label="Benign prostatic hyperplasia in men", sex="male"),
    _screen_disease("glaucoma", "23986001"),
    _screen_disease("osteoporosis", "64859006"),
    _screen_disease("osteopenia", "312894000"),
    _screen_disease("anemia", "271737000"),
    _screen_disease("iron_deficiency_anemia", "87522002"),
    _screen_disease("vitamin_d_deficiency", "34713006", label="Vitamin D deficiency"),
    _screen_disease("thrombocytopenia", "302215000"),  # Thrombocytopenic disorder
    _screen_disease("heart_failure", "84114007"),
    _screen_disease("stroke", "230690007"),  # Cerebrovascular accident
    _screen_disease("peripheral_vascular_disease", "400047006"),
    _screen_disease("venous_thromboembolism", "429098002", "128053003", "59282003"),  # vein; deep vein; pulmonary embolism
    _screen_disease("varicose_veins", "72866009", label="Varicose veins of the legs"),  # Varicose veins of lower extremity
    _screen_disease("obesity", "414916001"),
    _screen_disease("steatotic_liver_disease", "197321007", label="Steatotic (fatty) liver disease"),  # Steatotic liver disease
    _screen_disease("kidney_stone", "95570007", label="Kidney stones"),  # Kidney stone
    _screen_disease("gallstones", "235919008"),  # Gallstone
    _screen_disease("diverticular_disease", "397881000"),
    _screen_disease("hemorrhoids", "70153002"),
    _screen_disease("irritable_bowel_syndrome", "10743008"),
    _screen_disease("peptic_ulcer", "13200003"),
    _screen_disease("pancreatitis", "75694006"),
    _screen_disease("inguinal_hernia", "396232000"),
    _screen_disease("rheumatoid_arthritis", "69896004"),
    _screen_disease("fibromyalgia", "203082005"),
    _screen_disease("spinal_stenosis", "76107001"),
    _screen_disease("carpal_tunnel_syndrome", "57406009"),
    _screen_disease("plantar_fasciitis", "202882003"),
    _screen_disease("atopic_dermatitis", "24079001"),
    _screen_disease("acne", "11381005"),
    _screen_disease("rosacea", "398909004"),
    _screen_disease("actinic_keratosis", "201101007"),
    _screen_disease("basal_cell_carcinoma", "254701007", label="Basal cell carcinoma of the skin"),  # Basal cell carcinoma of skin
    _screen_disease("melanoma", "372244006", label="Malignant melanoma"),
    _screen_disease("uterine_leiomyoma", "95315005", label="Uterine leiomyoma in women", sex="female"),
    _screen_disease("endometriosis", "129103003", label="Endometriosis in women", sex="female"),  # Endometriosis (clinical)
    _screen_disease("polycystic_ovary_syndrome", "237055002", label="Polycystic ovary syndrome in women", sex="female"),
    _screen_disease("erectile_dysfunction", "860914002", label="Erectile dysfunction in men", sex="male"),
    _screen_disease("urinary_incontinence", "165232002"),
    _screen_disease("hyperthyroidism", "34486009"),
    _screen_disease("macular_degeneration", "267718000", label="Age-related macular degeneration"),  # Age related macular degeneration
    _screen_disease("hearing_loss", "15188001"),
    _screen_disease("chronic_sinusitis", "40055000"),
    _screen_disease("restless_legs", "32914008", label="Restless legs syndrome"),  # Restless legs
    _screen_disease("insomnia", "193462001"),
    _screen_disease("epilepsy", "84757009"),
    _screen_disease("attention_deficit_hyperactivity_disorder", "406506008"),
    _screen_disease("bipolar_disorder", "13746004"),
    _screen_disease("schizophrenia", "58214004"),
    _screen_disease("posttraumatic_stress_disorder", "47505003"),
    _screen_disease("obsessive_compulsive_disorder", "191736004", label="Obsessive-compulsive disorder"),
    _screen_disease("alcohol_use_disorder", "7200002", "66590003"),  # Alcoholism; Alcohol dependence
    _screen_disease("nicotine_dependence", "56294008"),
    _screen_disease("opioid_dependence", "75544000"),
)


# ---------------------------------------------------------------------------
# Quantitative traits from the OMOP `measurement` table
# ---------------------------------------------------------------------------
#
# BigQuery (measurement_sql) keeps the rows of an analyte's LOINC or All of Us physical-measurement concepts,
# converts their units, drops what the trait excludes, flags values on or after the first exposure to the trait's medication
# class, and averages each person-day into one occasion. Python (measurement_targets) applies the trait's
# value formula, keeps the untreated occasions or, with none, the treated ones by its TreatmentRule, and takes as target
# E[T_i | occasions] under phenotype_measurement's model. Codes and units were read off the public All of Us Data Browser
# (CDR 2025Q4R5).

# 18, 30: chosen by hand, until this replaces it: per-occasion measurement model with learned time-since-event smooths and a contamination component.
ADULT_AGE_YEARS = 18
# Values from an inpatient or emergency stay, or up to 30 days either side of
# it, reflect acute illness (infection, AKI, bleeding, transfusion, stress).
ACUTE_CARE_WINDOW_DAYS = 30
# A pregnancy record dated d can fall anywhere between conception and term, so
# the pregnancy spans at most 42 weeks (294 days, where post-term begins) before
# or after d; 12 more weeks cover the postpartum period as ACOG defines it
# (Committee Opinion 736, 2018), the recovery of weight, lipids, hemoglobin and
# blood pressure.
PREGNANCY_WINDOW_DAYS_BEFORE = 294
# 42 weeks, where post-term begins; ACOG Committee Opinion 736 (2018): postpartum through 12 weeks.
PREGNANCY_WINDOW_DAYS_AFTER = 294 + 84
# Condition/observation evidence of a current or recent pregnancy: every
# descendant of "Pregnancy, childbirth and puerperium finding" (O-chapter,
# Z33.1, Z3A, postpartum and delivery findings) and "Routine antenatal care"
# (Z34, observation domain) ...
PREGNANCY_SNOMED_CODES = ("248982007", "134435003")
# ... except the descendants that do not imply one: "Not pregnant", parity and
# gravidity findings (e.g. "Gravida 0"), "Previous pregnancies" and "Birth
# details" (the patient's own birth).
NON_PREGNANCY_SNOMED_CODES = ("60001007", "118212000", "366321006", "127362006", "366343003")
# OMOP Visit vocabulary codes of Inpatient, Emergency Room, and Emergency Room
# and Inpatient visits (ERIP is not a descendant of the other two).
ACUTE_CARE_VISIT_CODES = ("IP", "ER", "ERIP")
# measurement_type_concept_id "Patient self-report" (Type Concept OMOP4976938).
# OMOP / All of Us PPI concept ids.
SELF_REPORT_TYPE_CONCEPT_ID = 32865
# SNOMED concept_code of the '=' concept in the Meas Value Operator domain;
# any other operator ('<', '<=', '>=', '>') marks a censored result.
EQUALS_OPERATOR_SNOMED_CODE = "276136004"
# Unit label of a row with no unit concept (unit_concept_id NULL or 0), as
# the All of Us Data Browser labels it.
NO_UNIT_LABEL = "no unit"
# A clinical window side with this many days is unbounded.
UNBOUNDED_WINDOW_DAYS = -1
# Row exclusion reasons in the order the SQL CASE assigns them.
MEASUREMENT_EXCLUSION_REASONS = (
    "censored",
    "unrecognized_unit",
    # Every catalogued analyte is a positive quantity; zero or less is no reading.
    "nonpositive",
    "implausible",
    "self_reported",
    "under_minimum_age",
    "acute_care",
    "pregnancy",
    "clinical_exclusion",
)
MEASUREMENT_VALUE_FORMULAS = ("identity", "ckd_epi_2021")
WINDOW_DOMAINS = ("condition", "procedure", "drug")


@dataclass(frozen=True, slots=True)
class UnitConversion:
    """``canonical value = scale * reported value + offset`` for one unit label.

    The label is the lower-cased OMOP concept_name of the row's unit concept
    (NO_UNIT_LABEL when there is none), which is how All of Us reports it.
    """

    unit_label: str
    scale: float
    offset: float = 0.0


class TreatmentCorrection(Enum):
    # Untreated-equivalent value = measured value / amount.
    DIVIDE = "divide"
    # Untreated-equivalent value = measured value + amount.
    ADD = "add"
    # No validated correction exists: treated values are never used.
    EXCLUDE = "exclude"


@dataclass(frozen=True, slots=True)
class TreatmentRule:
    medication: MedicationClass
    correction: TreatmentCorrection
    amount: float | None
    citation: str

    def __post_init__(self) -> None:
        corrects = self.correction in (TreatmentCorrection.DIVIDE, TreatmentCorrection.ADD)
        if (self.amount is not None) != corrects:
            raise ValueError("a treatment rule has an amount exactly when it divides or adds")


@dataclass(frozen=True, slots=True)
class WindowConcept:
    """One root concept of a clinical window; its concept_ancestor descendants count too."""

    # "condition" (condition_occurrence), "procedure" (procedure_occurrence)
    # or "drug" (drug_exposure).
    domain: str
    vocabulary_id: str
    concept_code: str


@dataclass(frozen=True, slots=True)
class ClinicalWindow:
    """Measurements dated from days_before before to days_after after any
    record of these concepts are excluded (UNBOUNDED_WINDOW_DAYS: no limit on
    that side, so a window unbounded on both sides excludes the person)."""

    name: str
    concepts: tuple[WindowConcept, ...]
    days_before: int
    days_after: int

    def __post_init__(self) -> None:
        if not self.concepts:
            raise ValueError(f"{self.name}: a clinical window needs concepts")
        if any(concept.domain not in WINDOW_DOMAINS for concept in self.concepts):
            raise ValueError(f"{self.name}: window domains must be one of {WINDOW_DOMAINS}")
        if min(self.days_before, self.days_after) < UNBOUNDED_WINDOW_DAYS:
            raise ValueError(f"{self.name}: window days must be >= 0 or UNBOUNDED_WINDOW_DAYS")


@dataclass(frozen=True, slots=True)
class MeasurementDefinition:
    canonical_name: str
    aliases: tuple[str, ...]
    description: str
    loinc_codes: tuple[str, ...]
    canonical_unit: str
    unit_conversions: tuple[UnitConversion, ...]
    # All of Us physical-measurement (PPI) concepts matched on either concept
    # column, e.g. the enrollment protocol's computed blood-pressure mean ...
    physical_measurement_concept_ids: tuple[int, ...] = ()
    # ... and PPI source concepts whose rows are dropped (the individual
    # readings that protocol mean already summarizes).
    excluded_source_concept_ids: tuple[int, ...] = ()
    treatment: TreatmentRule | None = None
    clinical_windows: tuple[ClinicalWindow, ...] = ()
    minimum_age_years: float = ADULT_AGE_YEARS
    # "identity" models the measured analyte; "ckd_epi_2021" models the
    # race-free CKD-EPI 2021 eGFR computed per occasion from creatinine.
    value_formula: str = "identity"

    def __post_init__(self) -> None:
        if not self.loinc_codes or len(set(self.loinc_codes)) != len(self.loinc_codes):
            raise ValueError(f"{self.canonical_name}: LOINC codes must be non-empty and unique")
        unit_labels = [conversion.unit_label for conversion in self.unit_conversions]
        if len(set(unit_labels)) != len(unit_labels) or any(label != label.lower() for label in unit_labels):
            raise ValueError(f"{self.canonical_name}: unit labels must be unique and lower case")
        if UnitConversion(self.canonical_unit, 1.0) not in self.unit_conversions:
            raise ValueError(f"{self.canonical_name}: canonical unit must convert with scale 1, offset 0")
        if self.value_formula not in MEASUREMENT_VALUE_FORMULAS:
            raise ValueError(f"{self.canonical_name}: unknown value formula {self.value_formula!r}")


def _exclude_treated(medication: MedicationClass) -> TreatmentRule:
    return TreatmentRule(medication, TreatmentCorrection.EXCLUDE, None, _NO_CORRECTION)


def _units(*conversions: str | tuple[str, float] | tuple[str, float, float]) -> tuple[UnitConversion, ...]:
    """Unit conversions, a bare label's rows holding the canonical unit."""
    return tuple(UnitConversion(*((conversion, 1.0) if isinstance(conversion, str) else conversion)) for conversion in conversions)


def _screen_lab(
    name: str, description: str, *loinc_codes: str, unit_conversions: tuple[UnitConversion, ...],
    windows: tuple[ClinicalWindow, ...] = (), treatment: TreatmentRule | None = None,
) -> MeasurementDefinition:
    """A laboratory trait of the wide screen, in its first unit."""
    return MeasurementDefinition(
        name, (), description, loinc_codes, unit_conversions[0].unit_label, unit_conversions, treatment=treatment, clinical_windows=windows,
    )


def _conditions(*snomed_codes: str) -> tuple[WindowConcept, ...]:
    return tuple(WindowConcept("condition", "SNOMED", code) for code in snomed_codes)


def _drugs(*atc_codes: str) -> tuple[WindowConcept, ...]:
    return tuple(WindowConcept("drug", "ATC", code) for code in atc_codes)


_PELOSO_2014 = (
    "Peloso et al. 2014 AJHG 94:223 (after CTT 2005: lipid-lowering therapy lowers "
    "total cholesterol ~20% and LDL ~30%)"
)
_CUI_TOBIN = "Cui, Hopper & Harrap 2003 Hypertension; Tobin et al. 2005 Stat Med 24:2911"
_NO_CORRECTION = "no validated constant correction; treated values are not used"

# Clinical exclusion windows (SNOMED codes checked against the OMOP vocabulary).
# Leukemia, malignant lymphoma, multiple myeloma, myelodysplastic syndrome and
# myeloproliferative disorders, from 180 days before the first record on.
# 180, 90, 120, 7, 14, 30: chosen by hand, until this replaces it: per-occasion measurement model with learned time-since-event smooths and a contamination
# component.
HEMATOLOGIC_MALIGNANCY = ClinicalWindow(
    "hematologic_malignancy",
    _conditions("93143009", "118600007", "109989006", "109995007", "425333006"),
    180,
    UNBOUNDED_WINDOW_DAYS,
)
# Antineoplastic agents: cytopenias and macrocytosis over the following 90 days.
CHEMOTHERAPY = ClinicalWindow("chemotherapy", _drugs("L01"), 0, 90)
# "Administration of blood product" (SNOMED; ICD10PCS transfusion codes are
# its descendants) and CPT 36430: transfused red cells circulate ~120 days.
TRANSFUSION = ClinicalWindow(
    "transfusion",
    (WindowConcept("procedure", "SNOMED", "116762002"), WindowConcept("procedure", "CPT4", "36430")),
    0,
    120,
)
# A systemic antibacterial course marks an infection from a week before to
# two weeks after its start.
ANTIBACTERIAL_COURSE = ClinicalWindow("antibacterial_course", _drugs("J01"), 7, 14)
# Obstruction of bile duct, cholangitis, cholecystitis, calculus of bile duct.
ACUTE_HEPATOBILIARY = ClinicalWindow(
    "acute_hepatobiliary", _conditions("30144000", "82403002", "76581006", "30093007"), 30, 30
)
CIRRHOSIS = ClinicalWindow("cirrhosis", _conditions("19943007"), 0, UNBOUNDED_WINDOW_DAYS)
# End-stage renal disease, a transplanted kidney, dialysis or kidney transplant
# (SNOMED; CPT hemodialysis/dialysis evaluations and renal allotransplantation).
KIDNEY_REPLACEMENT = ClinicalWindow(
    "kidney_replacement",
    _conditions("46177005", "737295003")
    + (WindowConcept("procedure", "SNOMED", "108241001"), WindowConcept("procedure", "SNOMED", "70536003"))
    + tuple(WindowConcept("procedure", "CPT4", code) for code in ("90935", "90937", "90945", "90947", "50360", "50365")),
    0,
    UNBOUNDED_WINDOW_DAYS,
)
# Non-diabetic HbA1c: any diabetes mellitus record or glucose-lowering drug
# removes the person.
DIABETES = ClinicalWindow(
    "diabetes",
    _conditions("73211009") + _drugs(*GLUCOSE_LOWERING.atc_codes),
    UNBOUNDED_WINDOW_DAYS,
    UNBOUNDED_WINDOW_DAYS,
)
_BLOOD_COUNT_WINDOWS = (HEMATOLOGIC_MALIGNANCY, CHEMOTHERAPY, TRANSFUSION)
_CHOLESTASIS_WINDOWS = (ACUTE_HEPATOBILIARY, CIRRHOSIS)

# Unit labels All of Us attaches to each analyte whose value histograms (Data
# Browser) match the canonical unit, including mislabeled units: e.g. counts
# reported as "Kelvin per microliter" (K/uL read as kelvin), "nL" or
# "percent"; ALP in "gram per liter"; blood pressure and counts with no unit.
_BLOOD_COUNT_THOUSANDS_PER_MICROLITER = _units(
    "thousand per microliter",
    NO_UNIT_LABEL,
    "thousand per cubic millimeter",
    "billion per liter",
    "kelvin per microliter",
    "kelvin per cubic millimeter",
    "nl",
    "thousand",
    "number ten",
)
_MILLIGRAMS_PER_DECILITER = _units("milligram per deciliter", NO_UNIT_LABEL)
_MILLIMETERS_OF_MERCURY = _units("millimeter mercury column", NO_UNIT_LABEL, "unit")
_SCREEN_MILLIGRAMS_PER_DECILITER = _MILLIGRAMS_PER_DECILITER + _units("mg/dl", "milligram per milliliter")
_UNITS_PER_LITER = _units("unit per liter", NO_UNIT_LABEL, "international unit per liter", "iu/l", "nl")
# 1 mEq/L of a monovalent ion is 1 mmol/L.
_MONOVALENT_MILLIMOLES_PER_LITER = _units(
    "millimole per liter", NO_UNIT_LABEL, "milliequivalent per liter", "microequivalent per liter", "equivalent per liter"
)
_NANOGRAMS_PER_MILLILITER = _units("nanogram per milliliter", NO_UNIT_LABEL)
# 1 cell/uL = 0.001 thousand/uL.
_BLOOD_CELL_SUBTYPE_COUNTS = _BLOOD_COUNT_THOUSANDS_PER_MICROLITER + _units(
    ("cells per microliter", 0.001), ("per microliter", 0.001), ("cells/ul", 0.001), "no value"
)

# 903133, 903118, 903115, 903126: OMOP / All of Us PPI concept ids.
# 2.54000508, 2.54, 100, 30.48, 30.480061, 0.09148, 2.152, 0.1, 1.215, 10: inch, foot and US survey inch/foot to cm; creatinine 1 mg/mmol = 8.84 mg/g; NGSP-IFCC
# master equation (ngsp.org); 1 g/L = 0.1 g/dL; 1 mg/dL = 10 mg/L; magnesium 24.305 g/mol, divalent: 1 mEq/L = 1.215 mg/dL.
# 903109, 903114, 903130, 903110, 903129, 903106, 903112, 903105, 903108: OMOP / All of Us PPI concept ids.
# 15, 10, 0.7, 0.8: chosen by hand, until this replaces it: within-person learned treatment effect.
MEASUREMENT_DEFINITIONS: tuple[MeasurementDefinition, ...] = (
    # --- Anthropometrics and vital signs: enrollment physical measurements
    # (protocol means) plus EHR vitals as repeats.
    MeasurementDefinition(
        canonical_name="height",
        aliases=("body_height", "standing_height"),
        description="Measured adult body height (cm); stated (self-reported) height is excluded.",
        loinc_codes=("8302-2", "3137-7"),
        physical_measurement_concept_ids=(903133,),
        canonical_unit="centimeter",
        # EHR heights with no unit, "per minute" or "pound (US)" are inch
        # values (histograms 59-77); a cm value among them is a gross error, for the noise density to weigh.
        unit_conversions=_units(
            "centimeter",
            ("inch (us)", 2.54000508),
            ("inch (international)", 2.54),
            ("inches", 2.54),
            (NO_UNIT_LABEL, 2.54),
            ("per minute", 2.54),
            ("pound (us)", 2.54),
            ("meter", 100.0),
            ("foot (international)", 30.48),
            ("foot (us)", 30.4800610),
        ),
        # Growth is complete by 20, where the CDC growth charts end.
        minimum_age_years=20.0,
    ),
    MeasurementDefinition(
        canonical_name="body_mass_index",
        aliases=("bmi",),
        description="Body mass index (kg/m2).",
        # The enrollment BMI (PPI 903124) is not in the CDR. Every unit label on 39156-5 carries kg/m2 values.
        loinc_codes=("39156-5",),
        canonical_unit="kilogram per square meter",
        unit_conversions=_units(
            "kilogram per square meter",
            NO_UNIT_LABEL,
            "ratio",
            "percent",
            "link for gunter's chain (us)",
            "square meter",
            "unit",
        ),
        treatment=_exclude_treated(WEIGHT_LOWERING),
    ),
    MeasurementDefinition(
        canonical_name="systolic_blood_pressure",
        aliases=("sbp",),
        description="Systolic blood pressure (mmHg); the enrollment value is the mean of the 2nd and 3rd readings.",
        loinc_codes=("8480-6", "8459-0", "76534-7"),
        physical_measurement_concept_ids=(903118,),
        excluded_source_concept_ids=(903109, 903114, 903130),
        canonical_unit="millimeter mercury column",
        unit_conversions=_MILLIMETERS_OF_MERCURY,
        treatment=TreatmentRule(ANTIHYPERTENSIVE, TreatmentCorrection.ADD, 15.0, _CUI_TOBIN),
    ),
    MeasurementDefinition(
        canonical_name="diastolic_blood_pressure",
        aliases=("dbp",),
        description="Diastolic blood pressure (mmHg); the enrollment value is the mean of the 2nd and 3rd readings.",
        loinc_codes=("8462-4", "8453-3", "76535-4"),
        physical_measurement_concept_ids=(903115,),
        excluded_source_concept_ids=(903110, 903129, 903106),
        canonical_unit="millimeter mercury column",
        unit_conversions=_MILLIMETERS_OF_MERCURY,
        treatment=TreatmentRule(ANTIHYPERTENSIVE, TreatmentCorrection.ADD, 10.0, _CUI_TOBIN),
    ),
    MeasurementDefinition(
        canonical_name="heart_rate",
        aliases=("pulse", "resting_heart_rate"),
        description="Heart rate (beats/min); the enrollment value is the mean of the 2nd and 3rd readings.",
        # Pulse oximetry (8889-8) is mostly monitored care and is left out.
        loinc_codes=("8867-4",),
        physical_measurement_concept_ids=(903126,),
        excluded_source_concept_ids=(903112, 903105, 903108),
        canonical_unit="per minute",
        unit_conversions=_units("per minute", NO_UNIT_LABEL, "counts per minute", "% ref", "minute", "unit", "heartbeat"),
        treatment=_exclude_treated(HEART_RATE_LOWERING),
    ),
    # --- Blood counts.
    MeasurementDefinition(
        canonical_name="mean_corpuscular_volume",
        aliases=("mcv",),
        description="Mean corpuscular volume of red cells (fL).",
        # "u/m3" is cubic micrometers (= fL).
        loinc_codes=("787-2", "30428-7"),
        canonical_unit="femtoliter",
        unit_conversions=_units("femtoliter", NO_UNIT_LABEL, "u/m3"),
        clinical_windows=_BLOOD_COUNT_WINDOWS,
    ),
    MeasurementDefinition(
        canonical_name="platelet_count",
        aliases=("platelets", "plt"),
        description="Platelet count (10^3/uL).",
        # 778-1 is the manual count.
        loinc_codes=("777-3", "26515-7", "778-1"),
        canonical_unit="thousand per microliter",
        unit_conversions=_BLOOD_COUNT_THOUSANDS_PER_MICROLITER
        + _units(
            "microliter",
            "percent",
            "per cubic millimeter",
            "per microliter",
            "thousand per milliliter",
            "billion per microliter",
            "cells per microliter",
        ),
        clinical_windows=_BLOOD_COUNT_WINDOWS,
    ),
    MeasurementDefinition(
        canonical_name="white_blood_cell_count",
        aliases=("wbc", "leukocyte_count"),
        description="Leukocyte count (10^3/uL).",
        # 33256-9 is corrected for nucleated red cells, 804-5 the manual count.
        loinc_codes=("6690-2", "26464-8", "33256-9", "804-5"),
        canonical_unit="thousand per microliter",
        unit_conversions=_BLOOD_COUNT_THOUSANDS_PER_MICROLITER
        + _units("percent", "per microliter", "thousand per milliliter", "cubic millimeter", "ul", "billion per microliter"),
        clinical_windows=_BLOOD_COUNT_WINDOWS + (ANTIBACTERIAL_COURSE,),
    ),
    # --- Liver.
    MeasurementDefinition(
        canonical_name="total_bilirubin",
        aliases=("bilirubin",),
        description="Serum/plasma total bilirubin (mg/dL).",
        loinc_codes=("1975-2",),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER,
        clinical_windows=_CHOLESTASIS_WINDOWS,
    ),
    # --- Kidney.
    MeasurementDefinition(
        canonical_name="egfr_ckd_epi_2021",
        aliases=("egfr", "egfr_creatinine", "creatinine"),
        description=(
            "Creatinine eGFR, race-free CKD-EPI 2021 (Inker 2021 NEJM 385:1737), mL/min/1.73m2, "
            "computed per occasion from serum creatinine, age and sex at birth."
        ),
        # Whole-blood point-of-care creatinine (38483-4) is left out. The "micromole per liter" rows of 14682-9 carry
        # mg/dL values (0.3-2.1); a true umol/L value is a gross error, for the noise density to weigh.
        loinc_codes=("2160-0", "14682-9"),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("micromole per liter"),
        value_formula="ckd_epi_2021",
        clinical_windows=(KIDNEY_REPLACEMENT,),
    ),
    # --- Lipids.
    MeasurementDefinition(
        canonical_name="ldl_cholesterol",
        aliases=("ldl", "ldl_c"),
        description="LDL cholesterol, calculated or measured (mg/dL); pre-treatment values preferred.",
        loinc_codes=("13457-7", "2089-1", "18262-6", "49132-4", "12773-8"),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("milligram per deciliter calculated"),
        treatment=TreatmentRule(LDL_LOWERING, TreatmentCorrection.DIVIDE, 0.7, _PELOSO_2014),
    ),
    MeasurementDefinition(
        canonical_name="hdl_cholesterol",
        aliases=("hdl", "hdl_c"),
        description="HDL cholesterol (mg/dL); no treatment correction, as in the lipid consortia.",
        # The "milligram per milliliter" rows carry mg/dL values (median 50).
        loinc_codes=("2085-9",),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("milligram per milliliter"),
    ),
    MeasurementDefinition(
        canonical_name="triglycerides",
        aliases=("tg", "triglyceride"),
        description="Triglycerides, fasting or not (mg/dL); no treatment correction, as in the lipid consortia.",
        # 12951-0 is a calculated value; the rows of 14927-8 carry mg/dL labels and values, the "milligram per
        # milliliter" rows mg/dL values (median 112).
        loinc_codes=("2571-8", "3043-7", "12951-0", "14927-8"),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("milligram per milliliter"),
    ),
    MeasurementDefinition(
        canonical_name="total_cholesterol",
        aliases=("tc", "cholesterol"),
        description="Total cholesterol (mg/dL); pre-treatment values preferred.",
        # The "milligram per milliliter" and "gram per deciliter" rows carry mg/dL values (medians 175 and 192).
        loinc_codes=("2093-3",),
        canonical_unit="milligram per deciliter",
        unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("milligram per milliliter", "gram per deciliter"),
        treatment=TreatmentRule(LDL_LOWERING, TreatmentCorrection.DIVIDE, 0.8, _PELOSO_2014),
    ),
    # --- Glycemia.
    MeasurementDefinition(
        canonical_name="hemoglobin_a1c",
        aliases=("hba1c", "a1c"),
        description="Hemoglobin A1c in people without diabetes (NGSP %); IFCC mmol/mol converted.",
        loinc_codes=("4548-4", "17856-6", "17855-8", "4549-2", "59261-8"),
        canonical_unit="percent",
        # All of Us percent labels (some mislabeled; all carry % values); NGSP
        # % = 0.09148 * IFCC mmol/mol + 2.152 (ngsp.org/ifccngsp.asp).
        unit_conversions=_units(
            "percent",
            NO_UNIT_LABEL,
            "of total hemoglobin",
            "of total h",
            "percent total protein",
            "percent hemoglobin a1c",
            "percent hemoglobin",
            "percentage of total",
            "retired snomed uk drug extension concept, do not use, use concept indicated by the concept_relationship table, if any",
            ("millimole per mole", 0.09148, 2.152),
        ),
        clinical_windows=(DIABETES,),
    ),
    # --- The wide SV-gain screen's laboratory traits (benchmarks/bench_real/FASTPGS_SCREEN_PRESPEC.txt), not the
    # panel's. Unit labels and their value quartiles were read from an aggregate census of each LOINC code in the CDR
    # (labels and quartiles of cells of 40 or more people only, 2026-10-22). Labels that name another unit are listed
    # as canonical where their quartiles are the canonical unit's.
    _screen_lab("alanine_aminotransferase", "Alanine aminotransferase (U/L).", "1742-6", "1743-4", "1744-2",
                unit_conversions=_UNITS_PER_LITER, windows=_CHOLESTASIS_WINDOWS),
    _screen_lab("aspartate_aminotransferase", "Aspartate aminotransferase (U/L).", "1920-8", "30239-8",
                unit_conversions=_UNITS_PER_LITER, windows=_CHOLESTASIS_WINDOWS),
    _screen_lab("alkaline_phosphatase", "Alkaline phosphatase (U/L).", "6768-6",
                unit_conversions=_UNITS_PER_LITER, windows=_CHOLESTASIS_WINDOWS),
    _screen_lab("gamma_glutamyltransferase", "Gamma-glutamyltransferase (U/L).", "2324-2",
                unit_conversions=_UNITS_PER_LITER, windows=_CHOLESTASIS_WINDOWS),
    _screen_lab("albumin", "Serum/plasma albumin (g/dL).", "1751-7", "61151-7", "61152-5",
                unit_conversions=_units("gram per deciliter", NO_UNIT_LABEL, ("gram per liter", 0.1))),
    _screen_lab("total_protein", "Serum/plasma total protein (g/dL).", "2885-2",
                unit_conversions=_units("gram per deciliter", NO_UNIT_LABEL, "gram per deciliter calculated")),
    _screen_lab("calcium", "Serum/plasma calcium (mg/dL).", "17861-6", unit_conversions=_SCREEN_MILLIGRAMS_PER_DECILITER),
    _screen_lab("phosphate", "Serum/plasma phosphate (mg/dL).", "2777-1",
                unit_conversions=_SCREEN_MILLIGRAMS_PER_DECILITER, windows=(KIDNEY_REPLACEMENT,)),
    # Magnesium is 24.305 g/mol and divalent, so 1 mEq/L = 1.215 mg/dL.
    _screen_lab("magnesium", "Serum/plasma magnesium (mg/dL).", "19123-9",
                unit_conversions=_MILLIGRAMS_PER_DECILITER + _units("mg/dl", ("milliequivalent per liter", 1.215)),
                windows=(KIDNEY_REPLACEMENT,)),
    _screen_lab("sodium", "Serum/plasma sodium (mmol/L).", "2951-2", "2947-0", unit_conversions=_MONOVALENT_MILLIMOLES_PER_LITER),
    _screen_lab("potassium", "Serum/plasma potassium (mmol/L).", "2823-3",
                unit_conversions=_MONOVALENT_MILLIMOLES_PER_LITER, windows=(KIDNEY_REPLACEMENT,)),
    _screen_lab("chloride", "Serum/plasma chloride (mmol/L).", "2075-0", unit_conversions=_MONOVALENT_MILLIMOLES_PER_LITER),
    _screen_lab("bicarbonate", "Serum/plasma total carbon dioxide or bicarbonate (mmol/L).", "2028-9", "1963-8",
                unit_conversions=_units(
                    "millimole per liter", NO_UNIT_LABEL, "microequivalent per liter", "milliequivalent per milliliter"
                ), windows=(KIDNEY_REPLACEMENT,)),
    _screen_lab("urea_nitrogen", "Serum/plasma urea nitrogen (mg/dL).", "3094-0",
                unit_conversions=_SCREEN_MILLIGRAMS_PER_DECILITER, windows=(KIDNEY_REPLACEMENT,)),
    _screen_lab("urate", "Serum/plasma urate (mg/dL); values on antigout drugs are not used.", "3084-1",
                unit_conversions=_SCREEN_MILLIGRAMS_PER_DECILITER, windows=(KIDNEY_REPLACEMENT,), treatment=_exclude_treated(ANTIGOUT)),
    _screen_lab("glucose", "Serum/plasma glucose (mg/dL) in people without diabetes.", "2345-7",
                unit_conversions=_SCREEN_MILLIGRAMS_PER_DECILITER, windows=(DIABETES,)),
    # 1 uIU/mL = 1 mIU/L.
    _screen_lab("thyrotropin", "Thyroid stimulating hormone (mIU/L); values on thyroid preparations are not used.", "3016-3", "11580-8",
                unit_conversions=_units(
                    "milli-international unit per liter", NO_UNIT_LABEL, "micro-international unit per milliliter",
                    "microunit per milliliter", "miu/l", "uiu/ml", "no value", "milli-international unit per milliliter",
                ), treatment=_exclude_treated(THYROID_PREPARATIONS)),
    _screen_lab("free_thyroxine", "Free thyroxine (ng/dL); values on thyroid preparations are not used.", "3024-7",
                unit_conversions=_units("nanogram per deciliter", NO_UNIT_LABEL, "ng/dl"), treatment=_exclude_treated(THYROID_PREPARATIONS)),
    # 1 ug/L = 1 ng/mL.
    _screen_lab("ferritin", "Serum/plasma ferritin (ng/mL).", "2276-4",
                unit_conversions=_NANOGRAMS_PER_MILLILITER + _units("microgram per liter"), windows=(TRANSFUSION, ANTIBACTERIAL_COURSE)),
    _screen_lab("iron", "Serum/plasma iron (ug/dL).", "2498-4",
                unit_conversions=_units("microgram per deciliter", NO_UNIT_LABEL, "ug/dl", "mg/dl", "no value"), windows=(TRANSFUSION,)),
    _screen_lab("iron_binding_capacity", "Total iron binding capacity (ug/dL).", "2500-7",
                unit_conversions=_units("microgram per deciliter", NO_UNIT_LABEL, "mg/dl", "no value"), windows=(TRANSFUSION,)),
    _screen_lab("transferrin_saturation", "Iron saturation of transferrin (%).", "2502-3",
                unit_conversions=_units("percent", NO_UNIT_LABEL, "percent calculated", "percentage unit"), windows=(TRANSFUSION,)),
    _screen_lab("vitamin_b12", "Serum/plasma cobalamin (pg/mL).", "2132-9",
                unit_conversions=_units("picogram per milliliter", NO_UNIT_LABEL, "pg/ml", "no value")),
    _screen_lab("folate", "Serum/plasma folate (ng/mL).", "2284-8", unit_conversions=_NANOGRAMS_PER_MILLILITER),
    _screen_lab("vitamin_d", "25-hydroxyvitamin D (ng/mL).", "1989-3", "62292-8", unit_conversions=_NANOGRAMS_PER_MILLILITER),
    _screen_lab("c_reactive_protein", "High-sensitivity C-reactive protein (mg/L).", "30522-7",
                unit_conversions=_units("milligram per liter", NO_UNIT_LABEL, "mg/l", ("milligram per deciliter", 10.0)),
                windows=(ANTIBACTERIAL_COURSE,)),
    # Rows labelled as percentages are not counts.
    _screen_lab("eosinophil_count", "Eosinophil count (10^3/uL).", "711-2",
                unit_conversions=_BLOOD_CELL_SUBTYPE_COUNTS, windows=_BLOOD_COUNT_WINDOWS),
    _screen_lab("lymphocyte_count", "Lymphocyte count (10^3/uL).", "731-0",
                unit_conversions=_BLOOD_CELL_SUBTYPE_COUNTS, windows=_BLOOD_COUNT_WINDOWS),
)
# Analytes that define a disease through a LabCriterion without being panel traits.
# 8.84: inch, foot and US survey inch/foot to cm; creatinine 1 mg/mmol = 8.84 mg/g; NGSP-IFCC master equation (ngsp.org).
LAB_ANALYTE_DEFINITIONS: tuple[MeasurementDefinition, ...] = (
    MeasurementDefinition(
        canonical_name="urine_albumin_creatinine_ratio",
        aliases=("uacr", "albumin_creatinine_ratio"),
        description="Urine albumin/creatinine ratio (mg/g), for the KDIGO albuminuria criterion of CKD.",
        # 9318-7 albumin/creatinine and 14959-1 microalbumin/creatinine mass
        # ratios; 32294-1 albumin/creatinine ratio with its unit given per row.
        loinc_codes=("9318-7", "14959-1", "32294-1"),
        canonical_unit="milligram per gram",
        # Creatinine is 113.12 g/mol, so 1 mg/mmol (= 1 g/mol) is 8.84 mg/g.
        unit_conversions=_units(
            "milligram per gram", "microgram per milligram", ("milligram per millimole", 8.84), ("gram per mole", 8.84)
        ),
    ),
)


_Definition = TypeVar("_Definition", DiseaseDefinition, MeasurementDefinition)


def _is_called(definition: DiseaseDefinition | MeasurementDefinition, name: str) -> bool:
    """Whether ``name`` is the definition's canonical name or an alias, whatever the case, spaces and hyphens."""
    def plain(text: str) -> str:
        return text.strip().lower().replace("-", "_").replace(" ", "_")

    return plain(name) in map(plain, (definition.canonical_name, *definition.aliases))


def _named(definitions: Sequence[_Definition], name: str, kind: str) -> _Definition:
    for definition in definitions:
        if _is_called(definition, name):
            return definition
    raise ValueError(f"no {kind} is called {name!r}; there are: {', '.join(sorted(definition.canonical_name for definition in definitions))}")


def disease_named(name: str) -> DiseaseDefinition:
    return _named(DISEASE_DEFINITIONS, name, "disease")


def require_new_name(name: str, kind: str) -> None:
    """Refuse a run config's own ``kind``, a disease or trait, under a name that one defined here has."""
    if taken := [definition.canonical_name for definition in (*DISEASE_DEFINITIONS, *MEASUREMENT_DEFINITIONS) if _is_called(definition, name)]:
        raise ValueError(f"the run config defines a {kind} {name!r}, which is {taken[0]} already: name that one, or give yours another name.")


def disease_of(entry: str | Mapping[str, Any]) -> DiseaseDefinition:
    """The disease an entry of a run config's ``diseases`` names, or the one it defines, as the wide screen's are: ``{name,
    snomed_codes, sex}``, ``sex`` only where the disease has one. No disease or trait defined here may have its name."""
    if isinstance(entry, str):
        return disease_named(entry)
    require_new_name(entry["name"], "disease")
    return _screen_disease(entry["name"], *entry["snomed_codes"], sex=entry.get("sex"))


def trait_named(name: str) -> MeasurementDefinition:
    return _named(MEASUREMENT_DEFINITIONS, name, "trait")


def criterion_measurement(criterion: LabCriterion) -> MeasurementDefinition:
    """The trait or lab analyte a LabCriterion reads."""
    return _named(MEASUREMENT_DEFINITIONS + LAB_ANALYTE_DEFINITIONS, criterion.measurement, "measurement")
