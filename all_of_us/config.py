"""A run's configuration: its inputs, its people, its traits and what the fit reads, from the JSON file the user gives."""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from all_of_us import measurement_model
from all_of_us.cohort import CALLED_SOURCE, LONG_READ_SOURCE
from all_of_us.output_tables import TABLES
from all_of_us.trait_definitions import (
    DISEASE_DEFINITIONS,
    MEASUREMENT_DEFINITIONS,
    DiseaseDefinition,
    disease_of,
    require_new_name,
    trait_named,
)
from all_of_us.trait_queries import workspace_client
from sv_pgs import artifact, fit_model
from sv_pgs.code_arrays import Codec
from sv_pgs.dosage_store import chromosome_number

ARMS = ("snv_indel", "with_sv")
"""The study's two arms, fitted on the same people, folds and seeds, so that their held-out predictions are paired: ``snv_indel``
without the records of COMMUNITY_SV_MINIMUM_LENGTH and longer and the copy numbers, ``with_sv`` with every record."""
ARM_KEEPS_STRUCTURAL = {"snv_indel": False, "with_sv": True}
ALL_ROWS_MODEL = "all"
"""The model of a trait trained on every person who has the trait: the released score and the effects step's source.
The fit itself never holds rows out; the folds' models exist only to measure held-out accuracy."""
REGIONS_DIRECTORY = "regions"
"""The run directory's directory of its regions' runs (``WorkspaceConfig.fit_regions``), one directory each by name."""
FILE_NAME = re.compile(r"[a-z0-9_]+")
"""The name of a fit region or of a disease the config defines, which names files and directories: lowercase letters, digits and
underscores."""
BASELINE_DIRECTORY = "baselines"
"""``<run>/baselines/<method>.npz``, or the config's ``baseline_directory``: another method's held-out genetic scores on this
run's cohort (``write_baseline_scores``), one per person, so they stay in the workspace."""
KEY_HINTS = {
    "disease_likelihood": (
        "disease_likelihood is bernoulli, which models each person's probability of having a disease, with effects on the log-odds scale, or gaussian_working, "
        "which fits no and yes as the numbers 0 and 1, like a measured trait. The hours and costs known so far are for gaussian_working; for "
        "bernoulli, which takes longer, none are measured at a biobank's size yet."
    ),
    "tandem_repeats": (
        "tandem_repeats is the public GIAB v3.1 BED of all tandem repeats and homopolymers, GRCh38_AllTandemRepeatsandHomopolymers_slop5.bed.gz from "
        "https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/genome-stratifications/v3.1/GRCh38/LowComplexity/."
    ),
    "gene_annotation": (
        "gene_annotation is the public GENCODE v38 basic annotation GTF, gencode.v38.basic.annotation.gtf.gz from "
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/ (GRCh38, chr-prefixed contigs)."
    ),
    "genetic_map": (
        "genetic_map is null where every imputed record carries INFO/CM. For batches whose records lack it (AoU's popped "
        "batches declare it but carry it on no record) it is a path pattern over {chromosome} to the public Beagle GRCh38 PLINK maps, plink.GRCh38.map.zip from "
        "https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/plink.GRCh38.map.zip, unzipped: e.g. "
        "<dir>/no_chr_in_chrom_field/plink.{chromosome}.GRCh38.map."
    ),
    "direct_sv": (
        "direct_sv is null (no direct read-based rows) or {\"gatksv_calls\": a path pattern over {chromosome} to the CDR's "
        "GATK-SV call set, one VCF per chromosome, e.g. "
        "${CDR_STORAGE_PATH}/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v8.{chromosome}.vcf.gz}."
    ),
    "fit_memory_gb": (
        "fit_memory_gb is {\"host\": GB, \"card\": GB}, what a fit may take of the machine's memory, and what it plans with of each GPU's: what that has, "
        "divided by how many times its budget a fit was measured to take at its peak. `all-of-us memory` says what the fits need of the machine's."
    ),
}
"""What to point a key at, for the keys whose file is a public download or whose null changes what the run does."""


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _are_texts(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and all(_is_text(item) for item in value)


def _is_disease(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return _is_text(value)
    return (
        {"name", "snomed_codes"} <= set(value) <= {"name", "snomed_codes", "sex"}
        and _is_text(value["name"]) and FILE_NAME.fullmatch(value["name"]) is not None
        and _are_texts(value["snomed_codes"]) and len(value["snomed_codes"]) > 0
        and all(re.fullmatch("[0-9]+", code) for code in value["snomed_codes"])
        and value.get("sex") in (None, "female", "male")
    )


def _is_trait(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return _is_text(value)
    return set(value) == {"name", "table"} and all(map(_is_text, value.values())) and FILE_NAME.fullmatch(value["name"]) is not None


def _is_text_or_null(value: Any) -> bool:
    return value is None or _is_text(value)


def _path_or_null(value: str | None) -> Path | None:
    return None if value is None else Path(value)


def _unchanged(value: Any) -> Any:
    return value


def _column_names(*columns: str) -> tuple[str, Callable[[Any], bool], Callable[[Any], Any]]:
    return f"the names of the columns ({', '.join(columns)})", lambda value: _are_texts(value) and len(value) == len(columns), tuple


CONFIG_VALUES: tuple[tuple[str, Callable[[Any], bool], Callable[[Any], Any], tuple[str, ...]], ...] = (
    ("a path", _is_text, Path, ("run_directory", "tandem_repeats", "gene_annotation", "crosswalk", "ancestry", "relatedness")),
    ("a path or null", _is_text_or_null, _path_or_null, ("marker_directory", "baseline_directory", "left_out_people")),
    ("a path or null", _is_text_or_null, _unchanged,
     ("strata_directory", "bubble_split", "truth_calls", "genetic_map", "fit_variant_sites", "locus_panel")),
    ("a list of names", _are_texts, tuple, ("chromosomes", "export")),
    ("a list of names, or of {name, table} for a trait with a table of your own: a name of a-z, 0-9 and _, and the table's path",
     lambda value: isinstance(value, (list, tuple)) and all(map(_is_trait, value)), tuple, ("traits",)),
    ("a list of names, or of {name, snomed_codes, sex} for a disease the package does not define: a name of a-z, 0-9 and _, a list of codes "
     "as text, and 'female' or 'male' where only one sex has it",
     lambda value: isinstance(value, (list, tuple)) and all(map(_is_disease, value)), tuple, ("diseases",)),
    (*_column_names("research", "sequencing"), ("crosswalk_columns",)),
    (*_column_names("first", "second", "kinship"), ("relatedness_columns",)),
    ("null or {batches, batch_path}: a list of names, and their files' path pattern over {chromosome} and {batch}",
     lambda value: value is None or isinstance(value, Mapping) and set(value) == {"batches", "batch_path"} and _are_texts(value["batches"])
     and len(value["batches"]) > 0 and _is_text(value["batch_path"]),
     lambda value: None if value is None else HalfInput(CALLED_SOURCE, tuple(value["batches"]), value["batch_path"]), ("called_genotypes",)),
    ("'raw' or 'zstd'", lambda value: value in ("raw", "zstd"), _unchanged, ("codec",)),
    ("bernoulli or gaussian_working", lambda value: value in ("bernoulli", "gaussian_working"), _unchanged, ("disease_likelihood",)),
    ("a genome build's name", _is_text, _unchanged, ("genome_build",)),
    ("a boolean", lambda value: isinstance(value, bool), _unchanged, ("annotated_prior", "cross_fit")),
    ("a number in [0, 1)", lambda value: _is_number(value) and 0 <= value < 1, float,
     ("calibration_fraction", "fit_minimum_minor_allele_frequency", "fit_minimum_r2", "fit_minimum_sv_minor_allele_frequency", "fit_minimum_sv_r2")),
    ("an integer of at least 2, never rounded or coerced", lambda value: _is_integer(value) and value >= 2, _unchanged, ("fold_count",)),
    ("an integer of at least 0, never rounded or coerced", lambda value: _is_integer(value) and value >= 0, _unchanged, ("seed",)),
    ("{host, card}, two positive numbers of GB, or null",
     lambda value: value is None or isinstance(value, Mapping) and set(value) == {"host", "card"} and all(_is_number(gb) and 0 < gb < np.inf for gb in value.values()),
     lambda value: None if value is None else (float(value["host"]), float(value["card"])), ("fit_memory_gb",)),
    (f"a count of random orders in [0, {fit_model.DRAW_COUNT}], or null for a fit's own number of them",
     lambda value: value is None or _is_integer(value) and 0 <= value <= fit_model.DRAW_COUNT, _unchanged, ("mode_orders",)),
)
"""What the run config's plain values must be: how an error says it, its check, what the value becomes, and its keys."""


@dataclass(frozen=True, slots=True)
class HalfInput:
    """One half of the store: its batches of people in batch order, and each (chromosome, batch) file's path pattern."""

    label: str
    batches: tuple[str, ...]
    batch_path: str

    def path(self, chromosome: str, batch: str) -> Path:
        return Path(self.batch_path.format(chromosome=chromosome, batch=batch))


@dataclass(frozen=True, slots=True)
class PoppedSidecars:
    """The popped batches' sidecars: the strata directory, and bubble.split's path pattern over ``{chromosome}``."""

    strata_directory: Path
    bubble_split: str

    def bubble_split_path(self, chromosome: str) -> Path:
        return Path(self.bubble_split.format(chromosome=chromosome))


@dataclass(frozen=True, slots=True)
class PanelInputs:
    """The pre-registered panel test, frozen before any test phenotype is
    read: the outer fold its per-trait tests are read on, and each trait's non-negative weight, proportional to the
    trait's expected z under a power model that uses no SV biology. No weights where the run lacks one of the panel's traits:
    the test was planned for all of them, so it isn't made."""

    primary_fold: int
    weights: tuple[tuple[str, float], ...]

    @classmethod
    def from_mapping(cls, raw: Any, phenotypes: Sequence[str], fold_count: int) -> PanelInputs | None:
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or set(raw) != {"primary_fold", "weights"}:
            raise ValueError("panel is null or {primary_fold, weights}.")
        fold = raw["primary_fold"]
        if not _is_integer(fold) or not 0 <= fold < fold_count:
            raise ValueError(f"panel primary_fold must be an integer fold in [0, {fold_count}).")
        weights = raw["weights"]
        defined = {definition.canonical_name for definition in (*DISEASE_DEFINITIONS, *MEASUREMENT_DEFINITIONS)}
        if not isinstance(weights, Mapping):
            raise ValueError("panel weights are a number for each of the panel's diseases and traits.")
        if unknown := sorted(set(weights) - {*phenotypes, *defined}):
            raise ValueError(f"panel weights name {', '.join(unknown)}, which neither the run nor the package defines.")
        values = list(weights.values())
        if not all(_is_number(value) and 0 <= value < np.inf for value in values):
            raise ValueError("panel weights are finite and non-negative.")
        if not sum(values) > 0:
            raise ValueError("panel weights cannot all be 0.")
        tested = [name for name in phenotypes if name in weights] if set(weights) <= set(phenotypes) else []
        return cls(primary_fold=int(fold), weights=tuple((name, float(weights[name])) for name in tested))


@dataclass(frozen=True, slots=True)
class DirectSvInputs:
    """The ``direct_sv`` config: the GATK-SV call set as a path pattern over ``{chromosome}``, one VCF per store
    chromosome (samples named by research ID)."""

    gatksv_calls: str

    @classmethod
    def from_mapping(cls, raw: Any) -> DirectSvInputs | None:
        """None for a null ``direct_sv``, which adds no direct row; any key but ``gatksv_calls`` is refused."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or set(raw) != {"gatksv_calls"}:
            raise ValueError(f"direct_sv is null or names gatksv_calls and nothing else. {KEY_HINTS['direct_sv']}")
        calls = str(raw["gatksv_calls"])
        if "{chromosome}" not in calls:
            raise ValueError("direct_sv.gatksv_calls is a path pattern over {chromosome}: the call set is one VCF per chromosome.")
        return cls(calls)

    def gatksv_path(self, chromosome: str) -> Path:
        return Path(self.gatksv_calls.format(chromosome=chromosome))


@dataclass(frozen=True, slots=True)
class WorkspaceConfig:
    """The run's inputs, from the JSON config supplied inside the workspace. Every field without a default is a required key, so
    nothing runs on a default nobody chose. A path pattern names its chromosome as ``{chromosome}``."""

    run_directory: Path
    marker_directory: Path | None
    chromosomes: tuple[str, ...]
    imputed_halves: tuple[HalfInput, ...]
    truth_calls: str | None
    """Path pattern of the long-read hard calls on the imputed site list, samples named by research ID: the store's last half.
    None: no such half."""
    popped: PoppedSidecars | None
    """Popped batches' two keys, ``strata_directory`` and ``bubble_split``; None (both null) for plain imputed VCF/BCFs."""
    genetic_map: str | None
    """Path pattern of a PLINK-format map, read for a chromosome whose records do not all carry INFO/CM."""
    tandem_repeats: Path
    gene_annotation: Path
    crosswalk: Path
    crosswalk_columns: tuple[str, str]
    ancestry: Path
    relatedness: Path
    relatedness_columns: tuple[str, str, str]
    diseases: tuple[str, ...]
    disease_definitions: tuple[DiseaseDefinition, ...]
    """The definition of each of ``diseases``, in their order: the package's, or the config's own (``trait_definitions.disease_of``)."""
    traits: tuple[str, ...]
    trait_tables: Mapping[str, Path]
    """The traits, by name, whose values come from a table of the user's own (``phenotypes.read_own_table``) and not from the health records."""
    fold_count: int
    seed: int
    codec: Codec
    export: tuple[str, ...]
    """The report files the user has approved for staging, by name."""
    direct_sv: DirectSvInputs | None
    """The direct read-based channel's call set. None: the step adds no row and says so."""
    disease_likelihood: str
    """bernoulli or gaussian_working (KEY_HINTS). Without a default, since the fits' cost depends on it."""
    genome_build: str = "unspecified"
    calibration_fraction: float = 0.0
    annotated_prior: bool = True
    panel: PanelInputs | None = None
    cross_fit: bool = True
    """True: one model per fold, each scored on the fold it left out, and an all-rows model per trait. False: one model per trait,
    trained on every fold but the test fold (the panel's primary fold, else fold 0), scored on that one, and released."""
    fit_minimum_minor_allele_frequency: float = 0.0
    fit_minimum_r2: float = 0.0
    fit_minimum_sv_minor_allele_frequency: float = 0.0
    fit_minimum_sv_r2: float = 0.0
    """The fit leaves out records below these floors, the first two for small variants and the others for structural ones: the minor allele
    frequency over the store's samples (of a copy number the variance, ``fit_filtered``) and the measurement model's r^2. A small variant
    that costs a gene a copy is read from the lower of the two frequencies on (``fit.kind_floors``)."""
    fit_variant_sites: str | None = None
    """A site list (``listed_sites``), such as HapMap3's: of the records above the floors, the fit keeps the single-base
    substitutions at its sites and every structural record. None keeps them all."""
    fit_region: tuple[int, int, int] | None = None
    """A window (chromosome number, first position, last position), both ends included: the fit keeps only its records, of every
    class (``region_records``), under the same floors and site list. None keeps every chromosome whole."""
    fit_regions: tuple[tuple[str, tuple[int, int, int]], ...] | None = None
    """Named windows as fit_region's, each fitted alone: its steps from the fit on run in REGIONS_DIRECTORY/<name>
    (``region_runs``), on the steps before the fit that all share. A run sets fit_region or fit_regions, never both."""
    baseline_directory: Path | None = None
    """Where the report reads other methods' held-out scores (``baselines``); None is BASELINE_DIRECTORY of the run directory. The
    run mirror carries steps only, so scores written after a job's driver are kept in the bucket and named here."""
    left_out_people: Path | None = None
    """A list of research IDs (``across_traits.listed_people``) that the report's main number leaves out, or None: then it has none. Only the report reads it, so
    it can be named once everything else is finished. Neither an ID nor how many there are goes into a result or a log."""
    locus_panel: str | None = None
    """A panel of genome windows (benchmarks/bench_real/locus_panel.json's format) whose genetic variance the effects step reports
    per trait, arm and class (``locus_variance``), or None."""
    mode_orders: int | None = None
    """The random orders of every yes/no fit's mode search after the ridge start, 0 to fit_model.DRAW_COUNT.
    None: as many as ``full_data_fit.MODE_ORDERS``. In the fit's key."""
    called_genotypes: HalfInput | None = None
    """The genotypes of a run without imputation: calls (FORMAT/GT) of biallelic records, the same in every batch of people, who are
    named by research ID. ``imputed_halves`` is then empty."""
    fit_memory_gb: tuple[float, float] | None = None
    """The host's and each card's memory a fit plans with (``fit_budget``). It changes no model, so it isn't in the fit's key. None: no fit starts, a finished one stands."""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> WorkspaceConfig:
        """The config ``raw`` holds: every field without a default is required, a popped batch's two files as
        ``strata_directory`` and ``bubble_split``, a disease's definition in ``diseases``. A value that is not what its key takes
        (``CONFIG_VALUES``) is refused, never converted into one that is."""
        optional = {field.name: field.default for field in dataclasses.fields(cls) if field.default is not dataclasses.MISSING}
        required = {field.name for field in dataclasses.fields(cls)} - set(optional) - {"popped", "disease_definitions", "trait_tables"} | {"strata_directory", "bubble_split"}
        missing, unknown = sorted(required - set(raw)), sorted(set(raw) - required - set(optional))
        if missing or unknown:
            hints = "".join(f" {KEY_HINTS[key]}" for key in missing if key in KEY_HINTS)
            raise ValueError(f"the run config lacks {missing} and has unknown keys {unknown}; every key is required." + hints)
        values = {**optional, **raw}
        for what, accepts, convert, keys in CONFIG_VALUES:
            for key in keys:
                if not accepts(values[key]):
                    raise ValueError(f"{key} must be {what}.")
                values[key] = convert(values[key])
        if unknown := sorted(set(values["export"]) - set(TABLES)):
            raise ValueError(f"export names {', '.join(unknown)}, which no run writes. The tables that can leave the workspace are {', '.join(TABLES)}.")

        halves = values["imputed_halves"] = tuple(
            HalfInput(label=str(half["label"]), batches=tuple(str(batch) for batch in half["batches"]), batch_path=str(half["batch_path"]))
            for half in raw["imputed_halves"]
        )
        labels = [half.label for half in halves]
        if values["called_genotypes"] is not None:
            if halves or any(values[key] is not None for key in ("truth_calls", "strata_directory", "bubble_split")):
                raise ValueError("called_genotypes are all of a run's genotypes: imputed_halves is [], and truth_calls, strata_directory and bubble_split are null.")
        elif not halves or len(set(labels)) != len(labels) or LONG_READ_SOURCE in labels or any(not half.batches for half in halves):
            raise ValueError(f"imputed_halves needs distinct labels other than {LONG_READ_SOURCE!r}, each with its batches.")
        strata, bubbles = values.pop("strata_directory"), values.pop("bubble_split")
        if (strata is None) != (bubbles is None):
            raise ValueError("strata_directory and bubble_split are set together (popped batches) or null together (plain imputed VCF/BCFs).")
        values["popped"] = None if strata is None else PoppedSidecars(Path(strata), bubbles)
        values["direct_sv"] = DirectSvInputs.from_mapping(raw["direct_sv"])

        diseases = values["disease_definitions"] = tuple(map(disease_of, values["diseases"]))
        own = values["trait_tables"] = {entry["name"]: Path(entry["table"]) for entry in values["traits"] if isinstance(entry, Mapping)}
        for name in own:
            require_new_name(name, "trait")
        named = tuple(entry for entry in values["traits"] if isinstance(entry, str))
        for name, definition in zip(values["diseases"] + named, (*diseases, *map(trait_named, named)), strict=True):
            if isinstance(name, str) and definition.canonical_name != name:
                raise ValueError(f"name {name!r} by its canonical name, which model names and files carry.")
        values["diseases"] = tuple(definition.canonical_name for definition in diseases)
        values["traits"] = tuple(entry if isinstance(entry, str) else entry["name"] for entry in values["traits"])
        phenotypes = values["diseases"] + values["traits"]
        if len(set(phenotypes)) != len(phenotypes) or not phenotypes:
            raise ValueError("diseases and traits must name at least one phenotype, each once.")
        numbers = [chromosome_number(chromosome) for chromosome in values["chromosomes"]]
        if not numbers or len(set(numbers)) != len(numbers):
            raise ValueError("chromosomes must list each store chromosome once.")

        if values["fit_region"] is not None and values["fit_regions"] is not None:
            raise ValueError("a run sets fit_region (its own models' window) or fit_regions (a model set per named window), never both.")
        if values["fit_region"] is not None:
            values["fit_region"] = _fit_window(values["fit_region"], numbers, "fit_region")
        if values["fit_regions"] is not None:
            values["fit_regions"] = _named_fit_windows(values["fit_regions"], numbers)
        values["panel"] = PanelInputs.from_mapping(values["panel"], phenotypes, values["fold_count"])
        return cls(**values)

    def region_runs(self) -> tuple[tuple[str, WorkspaceConfig], ...]:
        """Each of ``fit_regions`` by name, as the run its steps from the fit on make: in REGIONS_DIRECTORY/<name> of the
        run directory (and of the marker and baseline directories), with the region's window as its fit_region. None
        without fit_regions."""
        return tuple(
            (name, dataclasses.replace(
                self, run_directory=self.run_directory / REGIONS_DIRECTORY / name, fit_region=window, fit_regions=None,
                marker_directory=None if self.marker_directory is None else self.marker_directory / REGIONS_DIRECTORY / name,
                baseline_directory=None if self.baseline_directory is None else self.baseline_directory / REGIONS_DIRECTORY / name,
            ))
            for name, window in self.fit_regions or ()
        )

    def baselines(self) -> Path:
        """The directory of other methods' held-out scores (``baseline_directory``)."""
        return self.run_directory / BASELINE_DIRECTORY if self.baseline_directory is None else self.baseline_directory

    def model_folds(self) -> tuple[int, ...]:
        """Each trait's models by the fold they leave out, in model order: every fold then fold_count (the all-rows
        model, which leaves out no one) when cross-fitting; the test fold alone for a single split."""
        return tuple(range(self.fold_count + 1)) if self.cross_fit else (self.test_fold(),)

    def fit_floors(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The least minor allele frequency and r^2 of the small variants that the fit reads, and of the structural ones."""
        return (
            (self.fit_minimum_minor_allele_frequency, self.fit_minimum_r2), (self.fit_minimum_sv_minor_allele_frequency, self.fit_minimum_sv_r2),
        )

    def test_fold(self) -> int:
        """The fold a single split tests, and the one the main number is read on when cross-fitting too: the panel's primary fold, 0 without one."""
        return 0 if self.panel is None else self.panel.primary_fold

    def batched_halves(self) -> tuple[HalfInput, ...]:
        """The store's halves that come in batches: the imputed ones, or the one of a run on called genotypes."""
        return self.imputed_halves if self.called_genotypes is None else (self.called_genotypes,)

    def input_kind(self) -> str:
        """What those halves' files are: popped or plain imputed batches, or called genotypes."""
        if self.called_genotypes is not None:
            return "called"
        return "plain" if self.popped is None else "popped"

    def truth_path(self, chromosome: str) -> Path:
        if self.truth_calls is None:
            raise ValueError("this run has no truth calls.")
        return Path(self.truth_calls.format(chromosome=chromosome))

    def genetic_map_path(self, chromosome: str) -> Path:
        if self.genetic_map is None:
            raise ValueError(
                f"{chromosome}: the batches' records lack INFO/CM, so their genetic positions come from genetic_map, which is "
                f"null; nothing assumes a rate of cM per Mb. {KEY_HINTS['genetic_map']}"
            )
        return Path(self.genetic_map.format(chromosome=chromosome))

    def half_labels(self) -> tuple[str, ...]:
        """Each store half's label: those of ``batched_halves``, then the long-read half's if there is one."""
        batched = tuple(half.label for half in self.batched_halves())
        return batched if self.truth_calls is None else (*batched, LONG_READ_SOURCE)


@dataclass(frozen=True, slots=True)
class WorkspaceBindings:
    """What the steps call of ``sv_pgs``: a run gets ``workspace_bindings``, a test doubles of the same signatures."""

    bigquery_client: Callable[[], Any]
    group_measurement_model: Callable[..., Any]
    pooled_measurement_model: Callable[..., Any]
    load_measurement_model: Callable[..., Any]
    fit: Callable[..., Any]
    save_model: Callable[..., None]
    load_model: Callable[..., Any]
    predict: Callable[..., Any]


def workspace_bindings() -> WorkspaceBindings:
    """The real ones."""
    return WorkspaceBindings(
        bigquery_client=workspace_client,
        group_measurement_model=measurement_model.group_measurement_model,
        pooled_measurement_model=measurement_model.pooled_measurement_model,
        load_measurement_model=measurement_model.MeasurementModel.load,
        fit=fit_model.fit,
        save_model=artifact.save_model,
        load_model=artifact.load_model,
        predict=artifact.predict_models,
    )


def _fit_window(window: Any, chromosomes: Sequence[int], key: str) -> tuple[int, int, int]:
    """A fit window (``WorkspaceConfig.fit_region``) from the config's {chromosome, start, end}: the number of one of
    the store's ``chromosomes`` and the window's first and last positions, integers never rounded or coerced."""
    if (
        not isinstance(window, Mapping) or set(window) != {"chromosome", "start", "end"} or not all(_is_integer(value) for value in window.values())
        or window["chromosome"] not in chromosomes or not 1 <= window["start"] <= window["end"]
    ):
        raise ValueError(
            f"{key} is {{chromosome, start, end}}: the number of one of the store's chromosomes and the window's first and last "
            "positions (1-based, both included, in the store's build); never rounded or coerced."
        )
    return window["chromosome"], window["start"], window["end"]


def _named_fit_windows(regions: Any, chromosomes: Sequence[int]) -> tuple[tuple[str, tuple[int, int, int]], ...]:
    """``WorkspaceConfig.fit_regions`` from the config's list of {name, chromosome, start, end}."""
    if not isinstance(regions, Sequence) or isinstance(regions, str) or not regions or not all(isinstance(entry, Mapping) for entry in regions):
        raise ValueError("fit_regions is null or a non-empty list of {name, chromosome, start, end}.")
    names = [entry.get("name") for entry in regions]
    if any(not isinstance(name, str) or not FILE_NAME.fullmatch(name) for name in names) or len(set(names)) != len(names):
        raise ValueError(f"each of fit_regions has a distinct name matching {FILE_NAME.pattern}: it names the region's directory.")
    return tuple(
        (name, _fit_window({key: value for key, value in entry.items() if key != "name"}, chromosomes, f"fit_regions[{index}]"))
        for index, (name, entry) in enumerate(zip(names, regions))
    )
