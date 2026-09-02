"""
Convert root to parquet files using uproot and Awkward
"""
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import awkward as ak
import numpy as np
import uproot
from tqdm import tqdm

from needle.etl.array import NestedArrayIndexer, resolve_paths

#: Per-event truth/weight arrays optionally written by
#: `three_body_decay.generator.save_data` alongside the always-present events/labels files. The
#: on-disk filename suffix (`threebodydecay_{suffix}_{label}.npy`) is reused verbatim as the
#: parquet column name.
THREE_BODY_DECAY_TRUTH_SUFFIXES = (
    "amp2",
    "f",
    "p_dalitz",
    "logp_dalitz",
    "p_12d",
    "logp_12d",
    "sign",
    "vegas_weight",
    "weights",
)

#: Four-vector components, in the order used by `three_body_decay.generator.save_data`'s
#: `(n_events, n_particles, 4)` events array, i.e. `[E, px, py, pz]`.
FOUR_VECTOR_COMPONENTS = ("E", "px", "py", "pz")


def convert_root_to_parquet(
    input_paths: str | Path,
    output_dir: str | Path,
    drop_branches: List[str] = ["fBits"],
    row_group_size: int | None = 1_000_000,
    step_size: str = "1 GB",
    output_file_basename: str = "events",
    test_mode: bool = False,
) -> None:
    """Convert a set of root files to equivalently represented Awkward Arrays in a parquet file.
    Useful for benchmarking purposes as the structure of the arrays remains the same between both
    file formats.

    Important:
        This conversion function assumes that there is only one level of nestedness (most common
        case in HEP). For example, columns like `Photon.Eta` will be correctly reproduced in the
        parquet file, while `GenJet.SoftDroppedJet.ref` will fail. In order to skip these columns,
        use the `drop_branches` argument to blacklist invalid names.

    Args:
        input_paths (str | Path): A str or glob pattern to a set of root files. This is passed to
            `uproot.iterate`. The canonical format would be `/path/to/files_*.root/` for example.
        output_dir (str | Path): A str or Path pointing to the directory where the output parquet
            files should be created. Assumes that this directory already exists. The output name is
            then decided by the `output_file_base_name` argument.
        drop_branches (List[str], optional): Which keywords to blacklist when going through the
            branches. If any of the str in the provided list matches a substring in the name of the
            branch, that branch will be dropped. For example, adding `"Genjet"` will remove all
            branches containing that keyword. Defaults to ["fBits"], since that column often breaks
            uproot when it tries to read Delphes-schema files.
        row_group_size (int | None, optional): Size of the row_groups in the final parquet file.
            Defaults to None, which reduces to the `ak.to_parquet` default.
        step_size (str, optional): Cache size for `uproot.iterate`. Defaults to "1 GB".
        output_file_basename (str, optional): Name base for the parquet files. Defaults to "events",
            with all files being named `events_0`... `events_<N>` where N is the number of root
            files.
        test_mode (bool, optional): Whether to only process a single root file. Defaults to False.
    """

    def filter_name_func(name: str) -> bool:
        return not any(d in name for d in drop_branches)

    total_num_files = len(resolve_paths(str(input_paths)))

    if all([(Path(output_dir) / f"{output_file_basename}_{i}.parquet").exists() for i in range(total_num_files)]):
        return None

    for i, array in tqdm(
        enumerate(
            uproot.iterate(
                files=input_paths,
                filter_name=filter_name_func,
                step_size=step_size,
            )
        ),
        total=total_num_files,
    ):
        output_path = Path(output_dir) / f"{output_file_basename}_{i}.parquet"

        if output_path.exists():
            continue

        groups = defaultdict(dict)
        columns = NestedArrayIndexer.list_all_fields(array, as_tuple=False, separator=".")  # type: ignore

        for column in columns:
            if not filter_name_func(column) or "." not in column:
                continue

            prefix, subfield = column.split(".", 1)
            groups[prefix][subfield] = array[column]  # type: ignore

        out_dict = {}

        for column, subarray in groups.items():
            if isinstance(subarray, dict):
                out_dict[column] = ak.zip(subarray, depth_limit=1)
            else:
                out_dict[column] = subarray

        out_array = ak.Array(out_dict)
        ak.to_parquet(out_array, output_path, row_group_size=row_group_size)

        if test_mode:
            break


def _discover_three_body_decay_labels(input_dir: str | Path) -> List[str]:
    """Find the labels present in a `three_body_decay.generator.save_data` output directory.

    Discovers labels from `threebodydecay_labels_{label}.npy` files (always written by
    `save_data`) rather than the meta JSON sidecars, since the latter are only written when
    `save_data` is called with `truth=...` and may be absent.

    Args:
        input_dir (str | Path): Directory containing `threebodydecay_labels_{label}.npy` files.

    Returns:
        List[str]: Sorted list of label strings (e.g. `["0", "1"]`), extracted from the labels
            file names.
    """
    labels_files = sorted(Path(input_dir).glob("threebodydecay_labels_*.npy"))
    prefix, suffix = "threebodydecay_labels_", ".npy"
    return [f.name[len(prefix) : -len(suffix)] for f in labels_files]


def load_three_body_decay_awkward_array(input_dir: str | Path, label: str) -> ak.Array:
    """Load a single `three_body_decay.generator.save_data` label as a nested Awkward Array.

    Builds the same in-memory schema written to parquet by :func:`convert_numpy_to_parquet`
    (`particle_1.E`/`.px`/`.py`/`.pz`, `particle_2.*`, `particle_3.*`, `label`, and any of
    :data:`THREE_BODY_DECAY_TRUTH_SUFFIXES` found on disk), without writing anything to disk.
    Useful for feeding the same underlying data into other parquet-writer libraries (e.g. for
    cross-library partitioning stress tests) without duplicating the schema-construction logic.

    Args:
        input_dir (str | Path): Directory containing the `threebodydecay_*.npy` files, as
            produced by `save_data`.
        label (str): Which label to load.

    Returns:
        ak.Array: Nested Awkward Array with one entry per raw generated event, in original order.

    Raises:
        FileNotFoundError: If the required `threebodydecay_{label}.npy` or
            `threebodydecay_labels_{label}.npy` file is missing.
    """
    input_dir = Path(input_dir)
    events_path = input_dir / f"threebodydecay_{label}.npy"
    labels_path = input_dir / f"threebodydecay_labels_{label}.npy"

    if not events_path.exists():
        raise FileNotFoundError(f"Missing required events file: {events_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing required labels file: {labels_path}")

    events = np.load(events_path)  # (n_events, n_particles, 4)
    event_labels = np.load(labels_path)  # (n_events,)

    out_dict = {}

    for particle_index in range(events.shape[1]):
        out_dict[f"particle_{particle_index + 1}"] = ak.zip(
            {
                component: np.ascontiguousarray(events[:, particle_index, component_index])
                for component_index, component in enumerate(FOUR_VECTOR_COMPONENTS)
            }
        )

    out_dict["label"] = event_labels

    for suffix in THREE_BODY_DECAY_TRUTH_SUFFIXES:
        truth_path = input_dir / f"threebodydecay_{suffix}_{label}.npy"

        if truth_path.exists():
            out_dict[suffix] = np.load(truth_path)

    return ak.Array(out_dict)


def convert_numpy_to_parquet(
    input_dir: str | Path,
    output_dir: str | Path,
    labels: Optional[List[str]] = None,
    row_group_size: int | None = 1_000_000,
    output_file_basename: str = "threebodydecay",
    skip_existing: bool = True,
) -> List[str]:
    """Convert `three_body_decay` simulator numpy output to parquet.

    Reads the numpy files written by `three_body_decay.generator.save_data` (events, labels, and
    the optional per-event truth/weight arrays) and writes one parquet file per label, using the
    same nested-Record convention as the rest of `needle-sbi`'s ETL layer (see
    :class:`needle.etl.array.NestedArrayIndexer`).

    Args:
        input_dir (str | Path): Directory containing the `threebodydecay_*.npy` files and
            `threebodydecay_meta_{label}.json` sidecars, as produced by `save_data`.
        output_dir (str | Path): Directory to write the output parquet file(s) and copied meta
            sidecar(s) to. Created if it does not already exist.
        labels (List[str], optional): Which labels to convert. If `None`, all labels found in
            `input_dir` (via its `threebodydecay_labels_*.npy` files) are converted.
        row_group_size (int | None, optional): Size of the row groups in the output parquet
            file(s). Defaults to 1,000,000.
        output_file_basename (str, optional): Basename for the output files. Output parquet files
            are named `{output_file_basename}_{label}.parquet`; the copied meta sidecar is named
            `{output_file_basename}_meta_{label}.json`. Defaults to `"threebodydecay"`.
        skip_existing (bool, optional): If `True` (default), skip any label whose output parquet
            file already exists instead of regenerating it.

    Returns:
        List[str]: Paths to the parquet files written (or already present and skipped).

    Note:
        Schema of the output parquet file, one row per raw generated event (in original order --
        this function never resamples or reorders events, to preserve the exact partition/
        row-group structure of the input):

        - Nested per-particle four-vectors: `particle_1.E`/`.px`/`.py`/`.pz`, `particle_2.*`,
          `particle_3.*`, ... (one `particle_N` group per particle in the events array).
        - `label`: the per-file class label (from `threebodydecay_labels_{label}.npy`).
        - Any of :data:`THREE_BODY_DECAY_TRUTH_SUFFIXES` found on disk (`amp2`, `f`, `p_dalitz`,
          `logp_dalitz`, `p_12d`, `logp_12d`, `sign`, `vegas_weight`, `weights`) -- these are
          optional per the upstream package (only written when `save_data` is called with
          `truth=...`), so missing files are silently skipped rather than raising.

        Global scalars (`Gamma`, `dPhi3`, `V_angles`, `config`) are not per-event and are therefore
        not written as parquet columns; the `threebodydecay_meta_{label}.json` sidecar is copied
        alongside the parquet file instead, so this information is never lost.

        Per the upstream package's own caveat (see `DOWNSTREAM_INSTRUCTIONS.md` in the
        `three-body-decay` repo): events are VEGAS **proposal** samples, not i.i.d. draws from the
        physical density. This function does not resample -- correct (re-)weighting using the
        `weights` column is left to the downstream consumer/training code.

    Raises:
        FileNotFoundError: If the required `threebodydecay_{label}.npy` or
            `threebodydecay_labels_{label}.npy` file is missing for a requested/discovered label.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if labels is None:
        labels = _discover_three_body_decay_labels(input_dir)

    os.makedirs(output_dir, exist_ok=True)
    output_paths: List[str] = []

    for label in tqdm(labels, desc="Converting three-body-decay labels"):
        output_path = output_dir / f"{output_file_basename}_{label}.parquet"
        output_paths.append(str(output_path))

        if output_path.exists() and skip_existing:
            continue

        out_array = load_three_body_decay_awkward_array(input_dir, label)
        ak.to_parquet(out_array, output_path, row_group_size=row_group_size)

        meta_path = input_dir / f"threebodydecay_meta_{label}.json"

        if meta_path.exists():
            output_meta_path = output_dir / f"{output_file_basename}_meta_{label}.json"
            shutil.copyfile(meta_path, output_meta_path)

    return output_paths
