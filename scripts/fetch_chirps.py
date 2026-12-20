"""Fetch CHIRPS v3.0 daily (sat, final) for Ethiopia and regrid to the project's 0.25° grid.

Reproduces the format of data/CHIRPS/{year}.nc (which were produced with
``cdo remapcon`` from chirps-v3.0.sat.{year}.days_p05.nc): conservative
remapping of the 0.05° field onto 0.25° cells centred on 3..15N, 33..48E,
with CDO's default "fracarea" normalisation (missing/ocean source cells are
excluded and the weights renormalised; a target cell is missing only if none
of its overlapping source cells is valid).

Only the Ethiopia window is read from the remote global file via HTTP range
requests (~100 MB per year instead of ~3 GB).

Usage:  python scripts/fetch_chirps.py YEAR [YEAR ...] --out DIR
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xarray as xr

URL = ("https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/sat/netcdf/byYear/"
       "chirps-v3.0.sat.{year}.days_p05.nc")
TEMPLATE = Path(__file__).resolve().parents[1] / "data" / "CHIRPS" / "2024.nc"
DST_LAT = np.arange(3.0, 15.0 + 1e-9, 0.25)
DST_LON = np.arange(33.0, 48.0 + 1e-9, 0.25)
DST_RES = 0.25


class HTTPFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests (small reads cached in blocks)."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache, self.nbytes = url, block, 0, {}, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, s, e):  # inclusive byte range
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={s}-{e}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if len(data) != e - s + 1:
                    raise IOError("short read")
                self.nbytes += len(data)
                return data
            except Exception:
                if attempt == 5:
                    raise

    def _blk(self, i):
        if i not in self.cache:
            s = i * self.block
            self.cache[i] = self._get(s, min(s + self.block, self.size) - 1)
            if len(self.cache) > 256:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if n > self.block:  # large (chunk) read: fetch directly
            b[:n] = self._get(self.pos, self.pos + n - 1)
        else:
            out, p = bytearray(), self.pos
            while len(out) < n:
                i, o = divmod(p, self.block)
                d = self._blk(i)[o:o + n - len(out)]
                out += d
                p += len(d)
            b[:n] = out
        self.pos += n
        return n


def overlap_weights(src_edges, dst_edges, f=lambda x: x):
    """W[j, i] = measure of overlap of src cell i with dst cell j under transform f."""
    lo = np.maximum(dst_edges[:-1, None], src_edges[None, :-1])
    hi = np.minimum(dst_edges[1:, None], src_edges[None, 1:])
    return np.where(hi > lo, f(np.clip(hi, lo, None)) - f(lo), 0.0)


def fetch_year(year: int):
    """Return (time, precip[t, lat, lon]) on the 0.25° grid for one year."""
    url = URL.format(year=year)
    fh = HTTPFile(url)
    with h5py.File(fh, "r") as h:
        lat = h["latitude"][:].astype(float)
        lon = h["longitude"][:].astype(float)
        t = h["time"][:].astype(float)
        units = h["time"].attrs["units"].decode()
        res = float(np.round(np.median(np.diff(lat)), 6))
        # source cells overlapping the target window (plus a margin of one cell)
        la0, la1 = DST_LAT[0] - DST_RES / 2, DST_LAT[-1] + DST_RES / 2
        lo0, lo1 = DST_LON[0] - DST_RES / 2, DST_LON[-1] + DST_RES / 2
        ilat = np.where((lat + res / 2 > la0) & (lat - res / 2 < la1))[0]
        ilon = np.where((lon + res / 2 > lo0) & (lon - res / 2 < lo1))[0]
        sl_lat, sl_lon = slice(ilat[0], ilat[-1] + 1), slice(ilon[0], ilon[-1] + 1)
        src = h["precip"][:, sl_lat, sl_lon].astype(float)  # (t, lat, lon)
        fill = float(h["precip"].attrs["_FillValue"][0])
    print(f"{year}: read {fh.nbytes / 1e6:.0f} MB, {src.shape[0]} days")
    src[src == fill] = np.nan
    slat, slon = lat[sl_lat], lon[sl_lon]
    s_lat_e = np.r_[slat - res / 2, slat[-1] + res / 2]
    s_lon_e = np.r_[slon - res / 2, slon[-1] + res / 2]
    d_lat_e = np.r_[DST_LAT - DST_RES / 2, DST_LAT[-1] + DST_RES / 2]
    d_lon_e = np.r_[DST_LON - DST_RES / 2, DST_LON[-1] + DST_RES / 2]
    Wy = overlap_weights(s_lat_e, d_lat_e, lambda x: np.sin(np.deg2rad(x)))  # spherical area
    Wx = overlap_weights(s_lon_e, d_lon_e)
    valid = ~np.isnan(src)
    num = np.einsum("ji,tik,lk->tjl", Wy, np.where(valid, src, 0.0), Wx, optimize=True)
    den = np.einsum("ji,tik,lk->tjl", Wy, valid.astype(float), Wx, optimize=True)
    out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    time = pd.to_datetime(t, unit="D", origin=pd.Timestamp(units.split("since")[1].strip().split()[0]))
    return time, out.astype("float32")


def write(year, time, precip, out_dir: Path):
    tpl = xr.open_dataset(TEMPLATE, engine="h5netcdf", decode_times=False)
    ds = xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), precip, dict(tpl.precip.attrs))},
        coords={
            "time": ("time", time.to_numpy(), {k: v for k, v in tpl.time.attrs.items()
                                                if k not in ("units", "calendar")}),
            "latitude": ("latitude", DST_LAT.astype("float32"), dict(tpl.latitude.attrs)),
            "longitude": ("longitude", DST_LON.astype("float32"), dict(tpl.longitude.attrs)),
        },
        attrs={**tpl.attrs,
               "history": f"{pd.Timestamp.now():%a %b %d %H:%M:%S %Y}: scripts/fetch_chirps.py "
                          f"(conservative remap, fracarea) of {URL.format(year=year)} "
                          f"to 0.25deg grid 3-15N, 33-48E\ncreated by Climate Hazards Center"},
    )
    for k in ("missing_value", "_FillValue"):
        ds.precip.attrs.pop(k, None)
    enc = {
        "precip": {"dtype": "float32", "_FillValue": np.float32(-9999.0),
                   "missing_value": np.float32(-9999.0)},
        "time": {"dtype": "float32", "units": "days since 1980-01-01", "calendar": "gregorian",
                 "_FillValue": np.float32(np.nan)},
        "latitude": {"dtype": "float32", "_FillValue": np.float32(np.nan)},
        "longitude": {"dtype": "float32", "_FillValue": np.float32(np.nan)},
    }
    tpl.close()
    path = out_dir / f"{year}.nc"
    ds.to_netcdf(path, engine="h5netcdf", encoding=enc)
    print(f"wrote {path}: {time[0].date()} .. {time[-1].date()}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("years", type=int, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for y in a.years:
        time, p = fetch_year(y)
        write(y, time, p, a.out)


if __name__ == "__main__":
    main()
