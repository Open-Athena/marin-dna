import asyncio

import numpy as np
from levanter.store.jagged_array import JaggedArrayStore


def test_wrapped_batch_can_read_first_row_twice(tmp_path):
    store = JaggedArrayStore.open(str(tmp_path), item_rank=1, dtype=np.int32)
    store.extend([np.array([n], dtype=np.int32) for n in range(5)])
    rows = asyncio.run(store.get_batch([0, 4, 0]))
    assert [row.tolist() for row in rows] == [[0], [4], [0]]
    assert [row.tolist() for row in store.get_batch_sync([0, 4, 0])] == [[0], [4], [0]]
