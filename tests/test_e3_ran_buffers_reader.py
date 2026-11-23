"""L1-KPM indication layout (E3SM-L1-KPM version 1) and the /e3_ran_buffers geometry.

Aerial, the OAI gNB and the E3 Controller send the same indication: the slot fields
at the root and the cell in ``cells[0]``. The region header has two layouts: the
200-octet one of Annex A.3 (Aerial, OAI) and the 64-octet one of the E3 Controller.
The rows are sized from the header, so a cell narrower than 273 PRBs reads too.
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from spectrum import e3_ran_buffers_reader as rb  # noqa: E402
from spectrum.defs import e3sm_oai_l1_kpm_pb2 as pb  # noqa: E402
from spectrum.e3_ran_buffers_reader import E3RanBuffersReader, SlotPointer  # noqa: E402

V1_1 = 0x00010100  # version of the 200-octet header


def _asn1(shm=b"/e3_ran_buffers", buf=1, idx=17, n_ant=2, mask=0x3FFF, cell_id=0, **root):
    obj = {"sfn": 512, "slot": 9, "nCells": 1, "timestamp": 1234567890123,
           "cells": [{"cellId": cell_id,
                      "iqSamples": {"shmName": shm, "bufferIndex": buf, "writeIndex": idx},
                      "nRxAnt": n_ant, "validSymbolMask": mask}]}
    obj.update(root)
    return rb._get_l1_kpm_v1_compiler().encode("L1KPM-Indication", obj)


def test_asn1_decodes_the_cells_layout():
    p = SlotPointer.from_bytes(_asn1(mask=0x1234, cell_id=42), encoding="asn1")
    assert p is not None
    assert (p.fh_buffer_index, p.fh_write_index) == (1, 17)
    assert (p.sfn, p.slot, p.n_rx_ant, p.timestamp_ns, p.cell_id) == (512, 9, 2, 1234567890123, 42)
    assert p.valid_symbol_mask == 0x1234


def test_asn1_zero_mask_is_kept():
    assert SlotPointer.from_bytes(_asn1(mask=0), encoding="asn1").valid_symbol_mask == 0


def test_asn1_absent_optional_fields_take_their_defaults():
    # Annex: a cell without validSymbolMask is all uplink; without nRxAnt, the 4 of a row
    obj = {"sfn": 1, "slot": 2,
           "cells": [{"iqSamples": {"shmName": b"/e3_ran_buffers", "bufferIndex": 0, "writeIndex": 1}}]}
    p = SlotPointer.from_bytes(rb._get_l1_kpm_v1_compiler().encode("L1KPM-Indication", obj),
                               encoding="asn1")
    assert (p.valid_symbol_mask, p.n_rx_ant, p.timestamp_ns) == (0x3FFF, 4, 0)


@pytest.mark.parametrize("bad", [b"", b"\x00\x01\x02"])
def test_asn1_that_does_not_decode_is_dropped(bad):
    assert SlotPointer.from_bytes(bad, encoding="asn1") is None


def test_asn1_without_cells_or_an_iq_reference_is_dropped():
    c = rb._get_l1_kpm_v1_compiler()
    assert SlotPointer.from_bytes(c.encode("L1KPM-Indication", {"sfn": 1, "slot": 2}), encoding="asn1") is None
    no_iq = {"sfn": 1, "slot": 2, "cells": [{"cellId": 1, "nRxAnt": 2}]}
    assert SlotPointer.from_bytes(c.encode("L1KPM-Indication", no_iq), encoding="asn1") is None


def test_the_flat_layout_of_older_gnbs_is_not_read():
    # sfn, slot, timestamp and the IQ reference at the root: no cells, no pointer
    flat = {"iq_samples": {"shm_name": "/e3_ran_buffers", "fh_buffer_index": 1, "fh_write_index": 2},
            "sfn": 1, "slot": 2, "n_rx_ant": 2}
    assert SlotPointer.from_bytes(json.dumps(flat).encode()) is None


def test_json_cells_layout():
    obj = {"timestamp": 5, "sfn": 512, "slot": 9, "n_cells": 1,
           "cells": [{"cell_id": 7, "iq_samples": {"shm_name": "/e3_ran_buffers", "fh_buffer_index": 0,
                                                   "fh_write_index": 17},
                      "n_rx_ant": 4, "valid_symbol_mask": 16383}]}
    p = SlotPointer.from_bytes(json.dumps(obj).encode(), encoding="json")
    assert (p.fh_buffer_index, p.fh_write_index, p.sfn, p.slot, p.n_rx_ant, p.cell_id) == (0, 17, 512, 9, 4, 7)
    assert p.timestamp_ns == 5


@pytest.mark.parametrize("bad", [b"[]", b'{"cells": []}', b'{"cells": [1]}', b'{"cells": [{}]}'])
def test_json_without_an_iq_reference_is_dropped(bad):
    assert SlotPointer.from_bytes(bad, encoding="json") is None


def test_protobuf_cells_layout():
    msg = pb.L1KPMIndication(timestamp=99, sfn=7, slot=3)
    cell = msg.cells.add(cell_id=1, n_rx_ant=4, valid_symbol_mask=0x1FF)
    cell.iq_samples.shm_name = b"/e3_ran_buffers"
    cell.iq_samples.buffer_index = 1
    cell.iq_samples.write_index = 5
    p = SlotPointer.from_bytes(msg.SerializeToString(), encoding="protobuf")
    assert (p.fh_buffer_index, p.fh_write_index, p.sfn, p.slot, p.cell_id) == (1, 5, 7, 3, 1)
    assert (p.n_rx_ant, p.timestamp_ns, p.valid_symbol_mask) == (4, 99, 0x1FF)


def test_protobuf_without_a_cell_or_an_iq_reference_is_dropped():
    assert SlotPointer.from_bytes(pb.L1KPMIndication(sfn=1).SerializeToString(), encoding="protobuf") is None
    msg = pb.L1KPMIndication(sfn=1)
    msg.cells.add(cell_id=1)
    assert SlotPointer.from_bytes(msg.SerializeToString(), encoding="protobuf") is None


def _header(version, fh_buffer_size, num_fh_samples, num_fh_rows):
    """A header of the layout ``version`` names, the other streams' fields 0."""
    named = [version, fh_buffer_size, 0, 0, num_fh_samples, num_fh_rows, 0, 0, 0]
    total = 64 if version == 1 else 200
    return struct.pack("<9I", *named) + bytes(total - 36)


def _write_region(path, ports, prbs, rows, fill, version=1):
    """A region: header, then two buffers of rows (a controller sizes them from its radio)."""
    row_samples = ports * rb.N_SYMBOLS * prbs * rb.N_SC_PER_PRB * 2
    row_bytes = row_samples * 2
    body = np.zeros(2 * rows * row_samples, dtype=np.float16)
    for k in range(2 * rows):
        body[k * row_samples:(k + 1) * row_samples] = fill(k)
    with open(path, "wb") as f:
        f.write(_header(version, rows * row_bytes, row_samples, rows) + body.tobytes())
    return row_samples


@pytest.mark.parametrize("version,header_octets", [(1, 64), (V1_1, 200)])
def test_reader_takes_the_row_size_from_the_header(tmp_path, version, header_octets):
    path = tmp_path / "e3_ran_buffers"
    _write_region(path, ports=2, prbs=106, rows=3, fill=lambda k: float(k), version=version)
    assert os.path.getsize(path) > header_octets
    with E3RanBuffersReader(fp16_beta=1.0, shm_path=str(path)) as r:
        assert r.num_fh_rows == 3
        # buffer 1, row 2 is the 5th row in the file (index 3 + 2)
        slot = r.read_slot(SlotPointer(1, 2, 0, 0, 0, 2, 0))
    assert slot.shape == (2, 14, 106 * 12, 2)
    assert float(slot.min()) == float(slot.max()) == 5.0


def test_reader_trims_to_n_rx_ant(tmp_path):
    path = tmp_path / "e3_ran_buffers"
    _write_region(path, ports=2, prbs=106, rows=2, fill=lambda k: 1.0)
    with E3RanBuffersReader(fp16_beta=1.0, shm_path=str(path)) as r:
        assert r.read_slot(SlotPointer(0, 0, 0, 0, 0, 1, 0)).shape[0] == 1


def test_reader_rejects_a_row_that_does_not_divide_into_whole_prbs(tmp_path):
    path = tmp_path / "e3_ran_buffers"
    _write_region(path, ports=2, prbs=106, rows=2, fill=lambda k: 1.0)
    with E3RanBuffersReader(fp16_beta=1.0, shm_path=str(path)) as r:
        # the indication says 3 antennas but the row holds 2
        assert r.read_slot(SlotPointer(0, 0, 0, 0, 0, 3, 0)) is None


def test_reader_rejects_an_inconsistent_header(tmp_path):
    path = tmp_path / "e3_ran_buffers"
    path.write_bytes(_header(1, 1000, 100, 4) + bytes(2000))
    with pytest.raises(RuntimeError, match="inconsistent"):
        E3RanBuffersReader(shm_path=str(path)).open()


@pytest.mark.parametrize("version", [0, 2, 0x00020100, 0x00010000])
def test_reader_rejects_a_header_version_it_does_not_know(tmp_path, version):
    # Annex A.3: major version 1 with a minor version of 1 or more, or the 64-octet version 1
    path = tmp_path / "e3_ran_buffers"
    path.write_bytes(_header(version, 8, 4, 1) + bytes(200))
    with pytest.raises(RuntimeError, match="unsupported"):
        E3RanBuffersReader(shm_path=str(path)).open()


def test_reader_accepts_a_later_minor_version(tmp_path):
    path = tmp_path / "e3_ran_buffers"
    _write_region(path, ports=1, prbs=51, rows=2, fill=lambda k: 1.0, version=0x00010200)
    with E3RanBuffersReader(fp16_beta=1.0, shm_path=str(path)) as r:
        assert r.read_slot(SlotPointer(0, 1, 0, 0, 0, 1, 0)).shape == (1, 14, 51 * 12, 2)


def test_reader_rejects_a_region_shorter_than_its_buffers(tmp_path):
    path = tmp_path / "e3_ran_buffers"
    path.write_bytes(_header(V1_1, 100, 50, 1) + bytes(100))
    with pytest.raises(RuntimeError, match="shorter"):
        E3RanBuffersReader(shm_path=str(path)).open()


def test_oai_region_is_four_antennas_of_273_prbs(tmp_path):
    # OAI: 200-octet header, num_fh_samples = 366912 (4 x 14 x 273 x 12 x 2), 2 buffers of rows
    path = tmp_path / "e3_ran_buffers"
    row_samples = rb.ROW_BYTES // 2
    rows = 2
    path.write_bytes(_header(V1_1, rows * rb.ROW_BYTES, row_samples, rows) + bytes(2 * rows * rb.ROW_BYTES))
    with E3RanBuffersReader(fp16_beta=1.0, shm_path=str(path)) as r:
        slot = r.read_slot(SlotPointer(0, 1, 0, 0, 0, 2, 0))
    assert slot.shape == (2, 14, 273 * 12, 2)
