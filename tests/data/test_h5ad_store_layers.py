from pathlib import Path

import pytest


h5py = pytest.importorskip("h5py")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from smolpert.data.h5ad_store import H5adMatrixStore


def _write_csr(group, values):
    rows, columns = values.shape
    data = []
    indices = []
    indptr = [0]
    for row in values:
        nonzero = np.flatnonzero(row)
        data.extend(row[nonzero])
        indices.extend(nonzero)
        indptr.append(len(data))
    group.attrs["encoding-type"] = "csr_matrix"
    group.attrs["shape"] = (rows, columns)
    group.create_dataset("data", data=np.asarray(data, dtype=np.float32))
    group.create_dataset("indices", data=np.asarray(indices, dtype=np.int32))
    group.create_dataset("indptr", data=np.asarray(indptr, dtype=np.int64))


@pytest.mark.parametrize("x_layout", ["absent", "unsuitable"])
def test_named_layer_shape_and_rows_do_not_depend_on_x(tmp_path: Path, x_layout: str):
    path = tmp_path / f"layer-{x_layout}.h5ad"
    counts = np.asarray([[0, 1, 0], [2, 0, 3]], dtype=np.float32)
    with h5py.File(path, "w") as handle:
        _write_csr(handle.create_group("layers/counts"), counts)
        if x_layout == "unsuitable":
            handle.create_dataset("X", data=np.zeros((9, 7), dtype=np.float32))

    store = H5adMatrixStore(path)
    try:
        assert store.matrix_shape("layers/counts") == (2, 3)
        np.testing.assert_array_equal(store.fetch_layer_rows("counts", [1, 0]).toarray(), counts[[1, 0]])
        empty = store.fetch_layer_rows("counts", [])
        assert empty.shape == (0, 3)
        with pytest.raises(IndexError, match="2 rows"):
            store.fetch_layer_rows("counts", [2])
    finally:
        store.close()
