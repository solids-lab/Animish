#!/usr/bin/env python3
import argparse
import os
import numpy as np
import pandas as pd
import zlib
from typing import Tuple, Optional, List


class Voxelize:
    """
    CPU-only feature extractor for KITTI-style LiDAR point clouds (N,4) = [x,y,z,intensity].

    This is your improved GlobalAndSpatialFeatures implementation, kept under the name
    'Voxelize' so your existing pipeline (column name 'voxel') remains consistent.

    Output:
      voxel() -> tuple[float, ...] fixed length
    """

    def __init__(
        self,
        pointcloud: np.ndarray,

        # --- Curvature params ---
        curvature_k: int = 122,
        use_curvature_reflectance_ratio: bool = True,
        max_points_for_curvature: int = 6000,
        seed: Optional[int] = 0,

        # --- Angular grid params ---
        azimuth_range: Tuple[float, float] = (-np.pi, np.pi),
        elev_range: Tuple[float, float] = (-0.35, 0.35),
        az_bins: int = 360,
        el_bins: int = 64,

        # --- Repetition params ---
        block: int = 5,                 # odd >= 3
        quant: float = 0.25,
        min_sep: int = 20,
        collision_min_group: int = 4,

        # --- Options to reduce trivial “N is bigger” shortcuts ---
        include_raw_occupancy_features: bool = True,
        include_normalized_occupancy_features: bool = True,

        # --- Histogram controls ---
        hist_bins: int = 64,
    ) -> None:
        self._pc = np.asarray(pointcloud, dtype=np.float32)

        self.curvature_k = int(curvature_k)
        self.use_curv_ref_ratio = bool(use_curvature_reflectance_ratio)
        self.max_points_for_curvature = int(max_points_for_curvature)
        self.rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()

        self.az0, self.az1 = azimuth_range
        self.el0, self.el1 = elev_range
        self.az_bins = int(az_bins)
        self.el_bins = int(el_bins)

        if block % 2 == 0 or block < 3:
            raise ValueError("block must be odd and >= 3")
        self.block = int(block)
        self.quant = float(quant)
        self.min_sep = int(min_sep)
        self.collision_min_group = int(collision_min_group)

        self.include_raw_occ = bool(include_raw_occupancy_features)
        self.include_norm_occ = bool(include_normalized_occupancy_features)

        self.hist_bins = int(hist_bins)

    def feature_names(self) -> List[str]:
        names = [
            # 20 global stats
            "x_mean", "x_min", "x_max", "x_range", "x_std",
            "y_mean", "y_min", "y_max", "y_range", "y_std",
            "z_mean", "z_min", "z_max", "z_range", "z_std",
            "i_mean", "i_min", "i_max", "i_range", "i_std",
            # 4 intensity-shape
            "i_entropy", "i_kurtosis_excess", "i_skewness", "i_peak_bin_ratio",
            # 1 curvature-reflectance
            "curv_reflect_ratio",
        ]

        if self.include_raw_occ:
            names += ["occ_mean", "occ_std", "occ_max", "occ_sparsity", "occ_entropy"]

        names += [
            "range_mean", "range_std", "range_min", "range_max",
            "grad_mean", "grad_std", "grad_p95",
            "rep_rate", "rep_cells_frac",
        ]

        if self.include_norm_occ:
            names += [
                "occ_mean_norm", "occ_std_norm", "occ_max_norm",
                "occ_sum_norm", "occ_cells_frac",
            ]

        return names

    def voxel(self) -> tuple:
        cloud = np.asarray(self._pc, dtype=np.float32)
        if cloud.ndim != 2 or cloud.shape[1] != 4:
            raise ValueError("Expected (N,4) cloud: [x,y,z,intensity].")

        # Remove non-finite rows safely
        finite_rows = np.all(np.isfinite(cloud), axis=1)
        cloud = cloud[finite_rows]
        if cloud.shape[0] == 0:
            return tuple([0.0] * len(self.feature_names()))

        x = cloud[:, 0]
        y = cloud[:, 1]
        z = cloud[:, 2]
        inten = cloud[:, 3]
        inten = np.where(np.isfinite(inten), inten, 0.0).astype(np.float32)

        # ===== A) Global features =====
        feats = [
            float(x.mean()), float(x.min()), float(x.max()), float(x.max() - x.min()), float(x.std()),
            float(y.mean()), float(y.min()), float(y.max()), float(y.max() - y.min()), float(y.std()),
            float(z.mean()), float(z.min()), float(z.max()), float(z.max() - z.min()), float(z.std()),
            float(inten.mean()), float(inten.min()), float(inten.max()), float(inten.max() - inten.min()), float(inten.std()),
        ]

        feats.append(self._entropy_hist(inten, bins=self.hist_bins))
        feats.append(self._kurtosis(inten))
        feats.append(self._skewness(inten))
        feats.append(self._peak_bin_ratio(inten, bins=self.hist_bins))

        if self.use_curv_ref_ratio:
            feats.append(self._curvature_reflectance_region_ratio(cloud))
        else:
            feats.append(0.0)

        # ===== B) Spatial features =====
        xyz = cloud[:, :3]
        rr, az, el = self._to_spherical(xyz)

        C, Rmin, n_inbounds = self._build_maps(rr, az, el)
        validR = np.isfinite(Rmin)
        validC = C > 0

        # Occupancy stats
        occ_vals = C[validC].astype(np.float32)
        occ_mean = float(np.mean(occ_vals)) if occ_vals.size else 0.0
        occ_std = float(np.std(occ_vals)) if occ_vals.size else 0.0
        occ_max = float(np.max(occ_vals)) if occ_vals.size else 0.0
        occ_sparsity = float(1.0 - (np.sum(validC) / (C.size + 1e-12)))
        occ_entropy = self._entropy_from_counts(occ_vals)

        # Range stats
        rv = Rmin[validR].astype(np.float32)
        r_mean = float(np.mean(rv)) if rv.size else 0.0
        r_std = float(np.std(rv)) if rv.size else 0.0
        r_min = float(np.min(rv)) if rv.size else 0.0
        r_max = float(np.max(rv)) if rv.size else 0.0

        # Range gradient stats
        G = self._range_grad_mag(Rmin)
        gv = G[np.isfinite(G)].astype(np.float32)
        g_mean = float(np.mean(gv)) if gv.size else 0.0
        g_std = float(np.std(gv)) if gv.size else 0.0
        g_p95 = float(np.percentile(gv, 95)) if gv.size else 0.0

        # Repetition scores (stable hashing)
        rep_rate, rep_cells_frac = self._repetition_scores(Rmin, validR)

        if self.include_raw_occ:
            feats.extend([occ_mean, occ_std, occ_max, occ_sparsity, occ_entropy])

        feats.extend([
            r_mean, r_std, r_min, r_max,
            g_mean, g_std, g_p95,
            rep_rate, rep_cells_frac,
        ])

        if self.include_norm_occ:
            N_in = float(max(1, n_inbounds))
            occ_mean_norm = float(occ_mean / N_in)
            occ_std_norm = float(occ_std / N_in)
            occ_max_norm = float(occ_max / N_in)
            occ_sum_norm = float(np.sum(C) / N_in)
            occ_cells_frac = float(np.sum(validC) / (C.size + 1e-12))
            feats.extend([occ_mean_norm, occ_std_norm, occ_max_norm, occ_sum_norm, occ_cells_frac])

        feats = [0.0 if (not np.isfinite(v)) else float(v) for v in feats]
        return tuple(feats)

    # ------------------------ Intensity distribution helpers ------------------------ #

    @staticmethod
    def _entropy_hist(r: np.ndarray, bins: int = 64) -> float:
        hist, _ = np.histogram(r, bins=bins)
        p = hist.astype(np.float64)
        s = p.sum()
        if s <= 0:
            return 0.0
        p /= s
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p)))

    @staticmethod
    def _skewness(r: np.ndarray) -> float:
        m = float(np.mean(r))
        s = float(np.std(r))
        if s < 1e-12:
            return 0.0
        z = (r - m) / s
        return float(np.mean(z ** 3))

    @staticmethod
    def _kurtosis(r: np.ndarray) -> float:
        m = float(np.mean(r))
        s = float(np.std(r))
        if s < 1e-12:
            return 0.0
        z = (r - m) / s
        return float(np.mean(z ** 4) - 3.0)

    @staticmethod
    def _peak_bin_ratio(r: np.ndarray, bins: int = 64) -> float:
        hist, _ = np.histogram(r, bins=bins)
        s = float(np.sum(hist))
        if s <= 0:
            return 0.0
        return float(np.max(hist) / s)

    # -------- Curvature + reflectance region ratio -------- #

    def _curvature_reflectance_region_ratio(self, cloud: np.ndarray) -> float:
        xyz = cloud[:, :3]
        inten = cloud[:, 3]
        n = xyz.shape[0]
        if n == 0:
            return 0.0

        # Subsample for speed
        if n > self.max_points_for_curvature:
            idx = self.rng.choice(n, size=self.max_points_for_curvature, replace=False)
            xyz_s = xyz[idx]
            i_s = inten[idx]
        else:
            xyz_s = xyz
            i_s = inten

        curv = self._curvature_pca(xyz_s, k=self.curvature_k)

        thr = float(np.quantile(i_s, 0.99))
        high = i_s >= thr

        mean_all = float(np.mean(curv)) if curv.size else 0.0
        if mean_all < 1e-12 or np.sum(high) < 5:
            return 0.0

        mean_high = float(np.mean(curv[high]))
        return float(mean_high / mean_all)

    def _curvature_pca(self, xyz: np.ndarray, k: int) -> np.ndarray:
        # CPU-only brute-force kNN. Keep max_points_for_curvature reasonable.
        n = xyz.shape[0]
        k_eff = min(max(10, k), n)
        out = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p = xyz[i]
            d2 = np.sum((xyz - p) ** 2, axis=1)
            idx = np.argpartition(d2, k_eff - 1)[:k_eff]
            nb = xyz[idx]
            c = nb.mean(axis=0)
            X = nb - c
            cov = (X.T @ X) / max(1, len(nb))
            eig = np.linalg.eigvalsh(cov)
            s = float(np.sum(eig))
            out[i] = float(eig[0] / (s + 1e-12)) if s > 0 else 0.0
        return out

    # ------------------------ Spatial helpers ------------------------ #

    @staticmethod
    def _to_spherical(xyz: np.ndarray):
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rr = np.sqrt(x * x + y * y + z * z) + 1e-12
        az = np.arctan2(y, x)
        el = np.arctan2(z, np.sqrt(x * x + y * y) + 1e-12)
        return rr, az, el

    def _build_maps(self, rr: np.ndarray, az: np.ndarray, el: np.ndarray):
        az_edges = np.linspace(self.az0, self.az1, self.az_bins + 1)
        el_edges = np.linspace(self.el0, self.el1, self.el_bins + 1)

        a = np.digitize(az, az_edges) - 1
        e = np.digitize(el, el_edges) - 1
        inb = (a >= 0) & (a < self.az_bins) & (e >= 0) & (e < self.el_bins)

        a = a[inb]
        e = e[inb]
        r0 = rr[inb]
        n_inbounds = int(r0.size)

        C = np.zeros((self.az_bins, self.el_bins), dtype=np.float32)
        Rmin = np.full((self.az_bins, self.el_bins), np.inf, dtype=np.float32)

        for ai, ei, ri in zip(a, e, r0):
            C[ai, ei] += 1.0
            if ri < Rmin[ai, ei]:
                Rmin[ai, ei] = ri

        Rmin[~np.isfinite(Rmin)] = np.nan
        return C, Rmin, n_inbounds

    @staticmethod
    def _entropy_from_counts(counts: np.ndarray) -> float:
        if counts.size == 0:
            return 0.0
        p = counts / (np.sum(counts) + 1e-12)
        p = p[p > 0]
        H = -np.sum(p * np.log2(p))
        return float(H / (np.log2(len(p)) + 1e-12))

    @staticmethod
    def _range_grad_mag(Rmin: np.ndarray) -> np.ndarray:
        Rf = Rmin.copy()
        m = np.nanmean(Rf)
        if not np.isfinite(m):
            m = 0.0
        Rf[np.isnan(Rf)] = m

        du = 0.5 * np.abs(np.roll(Rf, -1, axis=0) - np.roll(Rf, 1, axis=0))
        dv = 0.5 * np.abs(np.roll(Rf, -1, axis=1) - np.roll(Rf, 1, axis=1))
        return np.sqrt(du * du + dv * dv).astype(np.float32)

    def _repetition_scores(self, Rmin: np.ndarray, valid: np.ndarray) -> Tuple[float, float]:
        k = self.block // 2
        if np.sum(valid) == 0:
            return 0.0, 0.0

        Rf = Rmin.copy()
        m = np.nanmean(Rf)
        if not np.isfinite(m):
            m = 0.0
        Rf[np.isnan(Rf)] = m

        coords = []
        hashes = []

        for i in range(k, self.az_bins - k):
            for j in range(k, self.el_bins - k):
                if not valid[i, j]:
                    continue
                blk = Rf[i - k:i + k + 1, j - k:j + k + 1]
                q = np.round(blk / self.quant).astype(np.int16)
                h = zlib.crc32(q.tobytes())
                hashes.append(h)
                coords.append((i, j))

        if not hashes:
            return 0.0, 0.0

        hashes = np.array(hashes, dtype=np.uint32)
        coords = np.array(coords, dtype=np.int32)

        order = np.argsort(hashes)
        hashes_s = hashes[order]
        coords_s = coords[order]

        repeated_centers = np.zeros((self.az_bins, self.el_bins), dtype=bool)
        repeated_blocks = 0
        total_blocks = len(hashes_s)

        start = 0
        while start < total_blocks:
            end = start + 1
            while end < total_blocks and hashes_s[end] == hashes_s[start]:
                end += 1

            group = coords_s[start:end]
            if len(group) >= self.collision_min_group:
                any_marked = False
                for idx in range(len(group)):
                    di = np.abs(group[idx] - group).sum(axis=1)
                    if np.any(di >= self.min_sep):
                        ii, jj = group[idx]
                        repeated_centers[ii, jj] = True
                        any_marked = True
                if any_marked:
                    repeated_blocks += len(group)

            start = end

        rep_rate = float(repeated_blocks / (total_blocks + 1e-12))
        rep_cells_frac = float(np.sum(repeated_centers) / (np.sum(valid) + 1e-12))
        return rep_rate, rep_cells_frac


def main():
    ap = argparse.ArgumentParser(description="Voxelize LiDAR files into feature tuples (CPU-only)")
    ap.add_argument("--input", required=True, help="Input CSV listing LiDAR files (must contain 'filename')")
    ap.add_argument("--output", required=True, help="Output CSV file")
    args = ap.parse_args()

    df = pd.read_csv(args.input, header=0)

    if "filename" not in df.columns:
        raise ValueError("Input CSV must contain column 'filename'")

    out_rows = []

    for row in df.itertuples(index=False):
        fname = str(getattr(row, "filename", "")).strip()
        if not fname or fname.lower() == "nan":
            vox = "ERROR: empty filename"
        else:
            try:
                pc = np.fromfile(fname, dtype=np.float32).reshape(-1, 4)
                vox = tuple(Voxelize(pc).voxel())
            except Exception as e:
                vox = f"ERROR: {e}"

        rdict = row._asdict() if hasattr(row, "_asdict") else dict(zip(df.columns, row))
        rdict["voxel"] = str(vox)
        out_rows.append(rdict)

    out_df = pd.DataFrame(out_rows)

    # Preserve these columns if they exist
    for col in ["type(sim/real)", "class(Benign=0/Malignant=1)"]:
        if col in df.columns:
            out_df[col] = df[col].values

    # Drop legacy column if present
    if "Voxel" in out_df.columns:
        out_df.drop("Voxel", axis=1, inplace=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
