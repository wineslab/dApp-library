"""Reader for the gNB ``/e3_ran_buffers`` POSIX shm region.

An E3SM-L1-KPM (RAN function 2) agent publishes UL slot IQ samples in a fixed
header followed by two double-buffered FH (frequency-domain post-FFT) regions of
N rows each. A row is ``[ant][sym=14][sc=3276][I,Q=2]`` in FP16 (Annex A of the
specification, libe3 ``docs/e3sm/l1-kpm/``), i.e. 14 OFDM symbols of 273 PRBs x 12
subcarriers for each antenna of the row. The indication that goes with a row has
the grammar of E3SM-L1-KPM version 1, the one NVIDIA Aerial, the OAI gNB and the
E3 Controller send: ``timestamp``, ``sfn``, ``slot`` at the root and everything
of the cell in ``cells[0]`` (``cellId``, ``nRxAnt``, ``validSymbolMask`` and
``iqSamples``, the shared-memory reference). The on-wire shape depends on which
libe3 channel the dApp registered on:

  - JSON channel: an inline JSON object
        ``{"timestamp":..,"sfn":..,"slot":..,"n_cells":1,
           "cells":[{"cell_id":..,"n_rx_ant":..,"valid_symbol_mask":..,
                     "iq_samples":{"shm_name":"/e3_ran_buffers",
                                   "fh_buffer_index":B,"fh_write_index":W}}]}``

  - ASN.1 channel: an APER-encoded ``L1KPM-Indication`` (``defs/e3sm_layer1.asn``,
        the grammar of the specification, unchanged)

  - Protobuf channel: ``L1KPMIndication`` of ``defs/e3sm_oai_l1_kpm.proto``, the
        part of the ASN.1 form that the OAI gNB sends (the specification defines
        no Protobuf form)

All three decode to the same :class:`SlotPointer`. ``SlotPointer.from_bytes``
sniffs the first byte (``{`` vs. anything else) when no encoding is given.

The region header has two layouts: the 200-octet one of Annex A.3 (``version``
``0x00010100``, 50 fields) that Aerial and the OAI gNB write, and the 64-octet
one (``version`` ``1``, 16 fields) that the E3 Controller still writes. The IQ
buffers follow the header in both. The row size is not fixed either: a row has
``num_fh_samples`` 16-bit values (header), and the number of antennas of a row of
a narrower cell than 273 PRBs follows from the indication's ``nRxAnt``.

The reader mmaps the shm once at startup (read-only) and on each
indication peels the (B, W) row, unpacks FP16 → float32, and rescales
by ``1/fp16_beta`` so the values come out in the same Q1.15-equivalent
magnitude range the legacy int16 path used. That keeps existing dApp
threshold calibration valid without a separate retune.

Layout constants mirror ``openair2/E3AP/service_models/l1_kpm_sm/
e3_ran_buffers.h`` (``E3_RB_*``) and ``aerial-cuda-accelerated-ran/
cuPHY-CP/data_lake/e3_agent.hpp``.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Optional

import asn1tools
import numpy as np


SHM_NAME = "/e3_ran_buffers"
SHM_PATH = f"/dev/shm{SHM_NAME}"

# Layout constants (E3SM-L1-KPM Annex A.6.1; OAI's e3_ran_buffers.h)
N_ANTS = 4
N_SYMBOLS = 14
N_PRBS = 273
N_SC_PER_PRB = 12
N_SC_PER_SLOT = N_PRBS * N_SC_PER_PRB  # 3276
BYTES_PER_SAMPLE = 4  # 2 × FP16

# Row of the OAI gNB: 4 antennas of 273 PRBs
ROW_BYTES = N_ANTS * N_SYMBOLS * N_SC_PER_SLOT * BYTES_PER_SAMPLE  # 733824

# Header. Both layouts start with the same 9 fields: version, fh_buffer_size,
# pusch_buffer_size, hest_buffer_size, num_fh_samples, num_fh_rows,
# num_pusch_rows, num_hest_rows, max_hest_samples_per_row.
_HEADER_FMT = "<9I"
_HEADER_V1_SIZE = 64        # version 1: 9 fields + 7 reserved (the E3 Controller)
_HEADER_V1_1_SIZE = 200     # version 0x00010100: 50 fields (Aerial, the OAI gNB)
_HEADER_V1 = 1
_HEADER_MAJOR_1 = 1         # major version of Annex A.3, in bits 16 to 23


def _header_size(version: int) -> Optional[int]:
    """Octets of the header for ``version``, or None for a layout not supported.

    Annex A.3: a dApp accepts major version 1 with a minor version of 1 or more.
    """
    if version == _HEADER_V1:
        return _HEADER_V1_SIZE
    major, minor = (version >> 16) & 0xFF, (version >> 8) & 0xFF
    if major == _HEADER_MAJOR_1 and minor >= 1:
        return _HEADER_V1_1_SIZE
    return None


# ----------------------------------------------------------------------------
# E3SM-L1-KPM version 1 ASN.1 schema (the grammar of the specification, which the
# gNBs of OAI and the E3 Controller compile, unchanged).
#
# asn1tools' compile_files is heavy (~50 ms on cold disk), so the compiler
# is built once on first use and cached at module scope.
# ----------------------------------------------------------------------------

_L1_KPM_V1_SCHEMA_PATH = os.path.join(
    os.path.dirname(__file__), "defs", "e3sm_layer1.asn"
)
_l1_kpm_v1_compiler = None


def _get_l1_kpm_v1_compiler():
    """Return a cached asn1tools compiler for E3SM-L1-KPM version 1."""
    global _l1_kpm_v1_compiler
    if _l1_kpm_v1_compiler is None:
        _l1_kpm_v1_compiler = asn1tools.compile_files(
            _L1_KPM_V1_SCHEMA_PATH, codec="per"
        )
    return _l1_kpm_v1_compiler


@dataclass(frozen=True)
class SlotPointer:
    """Decoded shm coordinates from an L1-KPM (RF=2) indication.

    ``valid_symbol_mask`` is the gNB's 14-bit UL-symbol bitmap (bit s set =
    symbol s carries genuine off-air UL); ``0x3FFF`` when the field is absent.
    Sensing ranges do not ride here — they arrive on the RF=1 Spectrum SM (see
    :mod:`spectrum.e3_l2_sensing_reader`).
    """

    fh_buffer_index: int
    fh_write_index: int
    sfn: int
    slot: int
    cell_id: int
    n_rx_ant: int
    timestamp_ns: int
    valid_symbol_mask: int = 0x3FFF

    @classmethod
    def from_json_bytes(cls, data: bytes) -> Optional["SlotPointer"]:
        """Parse an L1-KPM indication payload as JSON.

        The slot fields are at the root and the cell's are in ``cells[0]``.
        Returns None if the payload is not the expected shape (e.g. a future SM
        emits a different telemetry id with a different schema).
        """
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

        if not isinstance(obj, dict):
            return None
        cells = obj.get("cells")
        if not isinstance(cells, list) or not cells or not isinstance(cells[0], dict):
            return None
        cell = cells[0]
        iq = cell.get("iq_samples")
        if not isinstance(iq, dict):
            return None

        try:
            return cls(
                fh_buffer_index=int(iq["fh_buffer_index"]),
                fh_write_index=int(iq["fh_write_index"]),
                sfn=int(obj.get("sfn", 0)),
                slot=int(obj.get("slot", 0)),
                cell_id=int(cell.get("cell_id", 0)),
                n_rx_ant=int(cell.get("n_rx_ant", N_ANTS)),
                timestamp_ns=int(obj.get("timestamp", 0)),
                valid_symbol_mask=int(cell.get("valid_symbol_mask", 0x3FFF)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @classmethod
    def from_asn1_bytes(cls, data: bytes) -> Optional["SlotPointer"]:
        """Parse an L1-KPM indication payload as APER bytes.

        Schema: ``L1KPM-Indication`` of defs/e3sm_layer1.asn; the IQ reference
        is ``cells[0].iqSamples``. Returns None if the buffer does not decode or
        the shm reference is missing.
        """
        try:
            decoded = _get_l1_kpm_v1_compiler().decode("L1KPM-Indication", data)
        except Exception:
            return None
        cells = decoded.get("cells")
        if not cells:
            return None
        cell = cells[0]
        iq = cell.get("iqSamples")
        if not isinstance(iq, dict):
            return None
        try:
            return cls(
                fh_buffer_index=int(iq["bufferIndex"]),
                fh_write_index=int(iq["writeIndex"]),
                sfn=int(decoded.get("sfn", 0)),
                slot=int(decoded.get("slot", 0)),
                cell_id=int(cell.get("cellId", 0)),
                n_rx_ant=int(cell.get("nRxAnt", N_ANTS)),
                timestamp_ns=int(decoded.get("timestamp", 0)),
                # INTEGER(0..16383) OPTIONAL; 0 is legal (all symbols DL/guard),
                # so no `or`, which would flip it to all-valid.
                valid_symbol_mask=int(cell.get("validSymbolMask", 0x3FFF)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @classmethod
    def from_protobuf_bytes(cls, data: bytes) -> Optional["SlotPointer"]:
        """Parse an L1-KPM indication payload as protobuf.

        Schema: L1KPMIndication from defs/e3sm_oai_l1_kpm.proto, kept in
        lockstep with the OAI protobuf-c encoder. Returns None if the buffer
        doesn't parse or ``cells[0].iq_samples`` is absent.
        """
        try:
            from .defs import e3sm_oai_l1_kpm_pb2 as _l1_pb2
            msg = _l1_pb2.L1KPMIndication()
            msg.ParseFromString(bytes(data))
        except Exception:
            return None
        if not msg.cells or not msg.cells[0].HasField("iq_samples"):
            return None
        cell = msg.cells[0]
        iq = cell.iq_samples
        try:
            return cls(
                fh_buffer_index=int(iq.buffer_index),
                fh_write_index=int(iq.write_index),
                sfn=int(msg.sfn),
                slot=int(msg.slot),
                cell_id=int(cell.cell_id),
                n_rx_ant=int(cell.n_rx_ant) if cell.HasField("n_rx_ant") else N_ANTS,
                timestamp_ns=int(msg.timestamp),
                valid_symbol_mask=int(cell.valid_symbol_mask)
                if cell.HasField("valid_symbol_mask") else 0x3FFF,
            )
        except (TypeError, ValueError):
            return None

    @classmethod
    def from_bytes(cls, data: bytes, encoding: str = None) -> Optional["SlotPointer"]:
        """Dispatch to the matching parser for ``encoding``.

        When ``encoding`` is given ("asn1"/"json"/"protobuf") it selects the
        parser directly (protobuf shares no byte-sniff discriminator with APER).
        When omitted, falls back to auto-detecting JSON vs APER by the first
        byte: JSON payloads start with ``{`` (0x7B), which is not a valid APER
        preamble byte for L1KPM-Indication, so a one-byte sniff is sufficient.
        """
        if not data:
            return None
        if encoding == "protobuf":
            return cls.from_protobuf_bytes(data)
        if encoding == "json":
            return cls.from_json_bytes(data)
        if encoding == "asn1":
            return cls.from_asn1_bytes(data)
        if data[0] == 0x7B:  # '{'
            return cls.from_json_bytes(data)
        return cls.from_asn1_bytes(data)


@dataclass(frozen=True)
class _Header:
    fh_buffer_size: int
    num_fh_rows: int
    row_bytes: int = ROW_BYTES


class E3RanBuffersReader:
    """Mmap-backed reader of ``/e3_ran_buffers``.

    Thread-safe for reads from a single thread per instance. Multiple
    threads should use multiple readers (mmap is cheap; the kernel
    page cache shares the underlying pages).
    """

    def __init__(self, fp16_beta: float = 1.0 / 2048.0, shm_path: str = SHM_PATH):
        self._shm_path = shm_path
        self._fp16_beta = float(fp16_beta)
        if self._fp16_beta <= 0.0:
            raise ValueError(f"fp16_beta must be positive, got {fp16_beta}")
        # 1/beta — multiply FP16 floats by this to recover Q1.15-equivalent magnitudes.
        self._rescale = 1.0 / self._fp16_beta
        self._mmap: Optional[mmap.mmap] = None
        self._header: Optional[_Header] = None
        self._fh_base_offset: int = _HEADER_V1_SIZE
        self._ino: Optional[int] = None

    def open(self) -> None:
        """Map the shm region. Raises FileNotFoundError if OAI hasn't
        published yet (the gNB creates the region on first UL slot)."""
        if self._mmap is not None:
            return

        with open(self._shm_path, "rb") as f:
            # mmap requires size — use the file's reported length. POSIX
            # shm regions are visible as files under /dev/shm so this works.
            f.seek(0, 2)
            size = f.tell()
            f.seek(0)
            self._mmap = mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ)
            self._ino = os.fstat(f.fileno()).st_ino

        # Parse the header: the first 9 fields are the same in both layouts, and
        # the version says how many octets the header takes.
        if size < struct.calcsize(_HEADER_FMT):
            self.close()
            raise RuntimeError(f"/e3_ran_buffers is too short for a header ({size} bytes)")
        version, fh_buffer_size, _, _, num_fh_samples, num_fh_rows, _, _, _ = struct.unpack_from(
            _HEADER_FMT, self._mmap, 0
        )
        header_size = _header_size(version)
        if header_size is None:
            self.close()
            raise RuntimeError(f"unsupported /e3_ran_buffers header version {version:#x}")
        self._fh_base_offset = header_size
        # A row is num_fh_samples 16-bit values (a controller sizes it from its
        # radio: section). A header that leaves it 0 is a fixed 4 x 273 row.
        row_bytes = num_fh_samples * 2 if num_fh_samples else ROW_BYTES
        if num_fh_rows == 0 or fh_buffer_size != num_fh_rows * row_bytes:
            self.close()
            raise RuntimeError(
                f"/e3_ran_buffers header inconsistent: fh_buffer_size={fh_buffer_size}"
                f" num_fh_rows={num_fh_rows} num_fh_samples={num_fh_samples}"
                f" (row_bytes={row_bytes})"
            )
        if size < header_size + 2 * fh_buffer_size:
            self.close()
            raise RuntimeError(
                f"/e3_ran_buffers is {size} bytes, shorter than its header and two IQ buffers"
                f" ({header_size + 2 * fh_buffer_size})"
            )
        self._header = _Header(
            fh_buffer_size=fh_buffer_size, num_fh_rows=num_fh_rows, row_bytes=row_bytes
        )

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        self._header = None
        self._ino = None

    def reopen_if_stale(self) -> bool:
        """Remap if the gNB recreated the shm region (restart → new inode).

        The gNB ``shm_unlink``s and recreates ``/e3_ran_buffers`` on init, so a
        stale mapping keeps returning frozen IQ with in-range indices and no
        error. Returns True if it remapped.
        """
        if self._mmap is None:
            return False
        try:
            live_ino = os.stat(self._shm_path).st_ino
        except OSError:
            live_ino = None
        if live_ino == self._ino:
            return False
        self.close()
        try:
            self.open()
        except (OSError, ValueError, RuntimeError, struct.error):
            # gNB gone or mid-recreate: the shm_open→ftruncate window exposes a
            # 0-byte / short / version-inconsistent segment. Caller's lazy-open
            # retries later; don't let it crash the read loop.
            pass
        return True

    @property
    def is_open(self) -> bool:
        return self._mmap is not None

    @property
    def num_fh_rows(self) -> int:
        return self._header.num_fh_rows if self._header else 0

    def read_slot(self, p: SlotPointer) -> Optional[np.ndarray]:
        """Read the slot at ``(p.fh_buffer_index, p.fh_write_index)``.

        Returns a float32 ndarray of shape ``[ant][sym][sc_per_slot][2]``
        where the trailing dim is ``[I, Q]``. Values are rescaled by
        ``1/fp16_beta`` so magnitudes match the legacy int16 path.
        ``ant`` is clamped to ``p.n_rx_ant`` (typically 1–4).

        Returns None if the reader is closed or the indices are out of
        range — caller should treat as a read-drop.
        """
        self.reopen_if_stale()
        if self._mmap is None or self._header is None:
            return None
        if p.fh_buffer_index not in (0, 1):
            return None
        if not (0 <= p.fh_write_index < self._header.num_fh_rows):
            return None

        row_bytes = self._header.row_bytes
        offset = (
            self._fh_base_offset
            + p.fh_buffer_index * self._header.fh_buffer_size
            + p.fh_write_index * row_bytes
        )

        # Annex A.6.1: a row is [N_ANT][14][3276][2] with N_ANT = num_fh_samples /
        # (2 x 14 x 3276), and the antennas from nRxAnt up have no defined
        # content (OAI zero-fills them). A row that is not a whole number of such
        # antennas belongs to a narrower cell (the E3 Controller sizes it from
        # its radio: section), and holds exactly nRxAnt antennas.
        row_words = row_bytes // 2
        per_ant_full = N_SYMBOLS * N_SC_PER_SLOT * 2
        if row_words % per_ant_full == 0:
            row_ants, sc_per_slot = row_words // per_ant_full, N_SC_PER_SLOT
        else:
            row_ants = int(p.n_rx_ant)
            per_ant = row_bytes // BYTES_PER_SAMPLE // N_SYMBOLS
            if row_ants < 1 or per_ant % row_ants or (per_ant // row_ants) % N_SC_PER_PRB:
                return None
            sc_per_slot = per_ant // row_ants

        # Build a zero-copy uint16 view over the FP16 bit pattern, then
        # reinterpret as float16 (numpy supports IEEE 754 half natively).
        # The view is read-only because the mmap is PROT_READ.
        raw = np.frombuffer(self._mmap, dtype=np.uint16, count=row_bytes // 2, offset=offset)
        fp16 = raw.view(np.float16).reshape(row_ants, N_SYMBOLS, sc_per_slot, 2)

        # Upcast to float32 and rescale. Trim to n_rx_ant — antennas beyond
        # what the gNB has are zero-filled by the writer; keeping them as
        # zeros would dilute energy if a caller summed across antennas.
        ants = max(1, min(int(p.n_rx_ant), row_ants))
        return (fp16[:ants].astype(np.float32) * self._rescale).reshape(
            ants, N_SYMBOLS, sc_per_slot, 2
        )

    def __enter__(self) -> "E3RanBuffersReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
