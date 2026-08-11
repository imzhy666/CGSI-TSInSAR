# -*- coding: utf-8 -*-
# GLS-MHT-B model selector for TS-InSAR displacement time series.
# The selector supports one-step AR(1)-based GLS whitening, candidate
# kinematic model comparison, Top-K ramp breakpoint preselection, and
# effect-size screening. Input and output displacements are in metres.
"""
GLS–MHT–B 选择器（含 B-method + Top-K 预选 + 相对改进阈值，单位=米）
- 遍历 T1–T6 候选；对“可行”候选（含 |dV|≥dv_min 等）：
  * 计算 F 统计量与自由度 (q, df2)
  * 以候选“附加子空间”的相似度构造相关矩阵 R，估计 m_eff
  * 统一功效阈值：p_crit = 1-(1-α0)^(1/m_eff)，c_q = F^{-1}(1-p_crit; q, df2)
  * 以 R_H = F / c_q 做最终选择；若 max R_H ≤ 1 → 接受 H0
- Top-K 预选：对 ramp 候选先用相关打分选 K 个最可能的 tc，再做精确拟合（显著提速）
- 相对改进阈值：RSS0/RSS_raw - 1 ≥ δ（默认 8%）不足则回退 H0（有效降低伪断点）
- 输出 RSS_raw（未加惩罚 RSS），供上层按“米”计算 RMSE / B_ratio 与统一 QC
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import math

try:
    from scipy.stats import f as Fdist
except Exception:
    Fdist = None


# ---------------- 控制参数（可按需微调） ----------------
PRESELECT_K = 3            # ramp 候选 Top-K 预选（0 = 关闭；建议 3~5）
REL_IMP_THRESHOLD = 0.15   # 相对改进阈值：RSS0/RSS_raw - 1 ≥ 8% 才接受备择

# ====================== 配置 ======================
@dataclass
class GLSConfig:
    # 基本
    use_gls: bool = True
    noise_model: str = "ar1"

    # ramp 搜索（grid 种子 + ±halfwin 展开；不做 dense 扫描以提速）
    ramp_topk: int = 10
    ramp_refine_halfwin: int = 2      # 兼容占位
    ramp_full_halfwin: int = 6
    tc_edge_min_days: int = 150
    min_gap_days: int = 180
    ramp_pair_topk: int = 0
    allow_two_ramps: bool = True

    # B-method 族错误率
    alpha0: float = 0.01             # 可在上层调节

    # 物理与惩罚（名称沿用历史；上层传“米/年”）
    dv_min_mm_per_yr: float = 0.8
    ramp_extra_penalty: float = 0.0   # 如使用须注意量纲为 m^2；建议 0

    # 2π 周跳检测（可关）
    slip_detect: bool = False
    lambda_cm: float = 5.546
    slip_tol_mm: float = 6.0
    slip_min_jump_mm: float = 15.0

    # 数值与性能
    use_float32: bool = True
    eps: float = 1e-12


# ====================== 工具函数 ======================
def year_fraction(dti: pd.DatetimeIndex) -> np.ndarray:
    days = (dti - dti[0]).days.values.astype(np.float64)
    return days / 365.25


def _safe(beta: np.ndarray, idx: int, default: float = 0.0) -> float:
    try:
        return float(beta[idx])
    except Exception:
        return float(default)


def _sin_cos(t: np.ndarray, period_years: float) -> Tuple[np.ndarray, np.ndarray]:
    w = 2.0 * math.pi / period_years
    return np.sin(w * t), np.cos(w * t)


def _ramp_column(t: np.ndarray, tc: float) -> np.ndarray:
    x = (t - tc)
    x[x < 0.0] = 0.0
    return x


def _ar1_whiten(y: np.ndarray, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """AR(1) 预白化（差分长度已对齐）"""
    y = np.asarray(y, float).reshape(-1)
    n = y.size
    if n < 3:
        return y, A, 0.0

    y0 = y - float(np.nanmean(y))
    dy0 = y0[1:] - y0[:-1]  # n-1
    dy1 = dy0[1:]           # n-2
    dy0_ = dy0[:-1]         # n-2

    num = float(np.dot(dy1, dy0_))
    den = float(np.dot(dy0_, dy0_) + 1e-12)
    rho = num / den if den > 0 else 0.0
    rho = float(np.clip(rho, -0.99, 0.99))

    y2 = y.copy()
    y2[1:] -= rho * y2[:-1]
    y2[0]  *= math.sqrt(max(1e-6, 1.0 - rho * rho))

    A2 = A.copy()
    A2[1:, :] -= rho * A2[:-1, :]
    A2[0,  :] *= math.sqrt(max(1e-6, 1.0 - rho * rho))
    return y2, A2, rho


# ====================== 基础列库 ======================
class BasisLibrary:
    def __init__(self, t: np.ndarray, cfg: GLSConfig, time_index: pd.DatetimeIndex):
        self.t = t.astype(np.float32 if cfg.use_float32 else np.float64)
        self.cfg = cfg
        self.time_index = time_index
        self.T = len(t)
        self.left_idx, self.right_idx = self._edge_span()
        self._build_tc_indices_grid()

    def baseline(self) -> np.ndarray:
        return np.column_stack([np.ones(self.T), self.t])

    def T2(self) -> np.ndarray:
        return self.t ** 2

    def T3(self) -> np.ndarray:
        s, c = _sin_cos(self.t, 1.0)
        return np.column_stack([s, c])

    def T4(self) -> np.ndarray:
        s1, c1 = _sin_cos(self.t, 1.0)
        s2, c2 = _sin_cos(self.t, 0.5)
        return np.column_stack([s1, c1, s2, c2])

    def T5(self) -> np.ndarray:
        s, c = _sin_cos(self.t, 1.0)
        return np.column_stack([s, c, self.t * s, self.t * c])

    def T6(self, tc_idx: int) -> np.ndarray:
        tc = float(self.t[tc_idx])
        return _ramp_column(self.t, tc)

    def _edge_span(self) -> Tuple[int, int]:
        left = 0
        right = self.T - 1
        if self.time_index.size > 1 and self.cfg.tc_edge_min_days > 0:
            t0 = self.time_index[0]
            t1 = self.time_index[-1]
            def _find_idx(target):
                return int(np.searchsorted(self.time_index.values, target.value))
            left = _find_idx(t0 + pd.Timedelta(days=self.cfg.tc_edge_min_days))
            right = _find_idx(t1 - pd.Timedelta(days=self.cfg.tc_edge_min_days))
            right = max(right, left + 2)
        return left, right

    def _build_tc_indices_grid(self):
        # grid seeds（与旧版兼容）
        left, right = self.left_idx, self.right_idx
        n = max(8, min(64, self.T // 6))
        grid = np.linspace(left, right, n, dtype=int)
        center = (left + right) // 2
        order = np.argsort(np.abs(grid - center))
        seeds = grid[order][:max(1, self.cfg.ramp_topk)]
        self.tc_indices_grid = list(sorted(set(int(i) for i in seeds)))

    def ramp_candidates(self) -> List[int]:
        left, right = self.left_idx, self.right_idx
        cand = set()
        hw = int(max(0, self.cfg.ramp_full_halfwin))
        for idx in self.tc_indices_grid:
            for j in range(idx - hw, idx + hw + 1):
                if 1 <= j <= (self.T - 2) and left <= j <= right:
                    cand.add(j)
        return sorted(cand)


# ====================== 选择器（含 B-method、Top-K、相对改进阈值） ======================
class GLSMHTSelector:
    def __init__(self, time_index: pd.DatetimeIndex, cfg: GLSConfig):
        self.time_index = pd.DatetimeIndex(time_index)
        self.t = year_fraction(self.time_index)
        self.T = len(self.t)
        self.cfg = cfg
        self.basis = BasisLibrary(self.t, cfg, self.time_index)

    # ---------- 周跳 ----------
    def _detect_phase_slips(self, y_m: np.ndarray) -> int:
        if not self.cfg.slip_detect:
            return 0
        y_mm = np.asarray(y_m, float) * 1000.0
        dy = np.diff(y_mm)
        two_pi = 27.73  # mm
        tol = max(1.0, float(self.cfg.slip_tol_mm))
        min_jump = float(self.cfg.slip_min_jump_mm)
        cnt = int(np.sum(np.abs(np.abs(dy) - two_pi) <= tol) + np.sum(np.abs(dy) >= min_jump))
        return cnt

    # ---------- 双断点距离 ----------
    def _pair_ok(self, i: int, j: int) -> bool:
        d1 = pd.Timestamp(self.time_index[i])
        d2 = pd.Timestamp(self.time_index[j])
        return (d2 - d1).days >= int(self.cfg.min_gap_days)

    # ---------- 枚举候选 ----------
    def _enumerate_models(self, ramp_ids: List[int]) -> List[List[str]]:
        parts = []
        parts.extend([[]])
        parts.extend([["T2"], ["T3"], ["T4"], ["T5"]])
        for r in ramp_ids:
            rid = f"T6#{int(r)}"
            parts.append([rid])
            parts.append(["T2", rid])
            parts.append(["T3", rid])
            parts.append(["T4", rid])
            parts.append(["T5", rid])
        if self.cfg.allow_two_ramps and self.cfg.ramp_pair_topk > 0 and len(ramp_ids) >= 2:
            pairs = []
            for i in range(len(ramp_ids)):
                for j in range(i + 1, len(ramp_ids)):
                    a, b = ramp_ids[i], ramp_ids[j]
                    if self._pair_ok(a, b):
                        pairs.append((a, b))
            pairs = pairs[: int(self.cfg.ramp_pair_topk)]
            for a, b in pairs:
                rid1, rid2 = f"T6#{int(a)}", f"T6#{int(b)}"
                parts.append([rid1, rid2])
                for base in (["T2"], ["T3"], ["T4"], ["T5"]):
                    parts.append(base + [rid1, rid2])
        keep = []
        for p in parts:
            kinds = set(x for x in p if x in {"T3", "T4", "T5"})
            if len(kinds) <= 1:
                keep.append(p)
        return keep

    # ---------- 设计矩阵 ----------
    def _design_for_parts(self, parts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回 (A, Qadd)：
          A    : baseline + parts 的设计矩阵
          Qadd : parts 的“附加子空间”在 baseline 正交补上的正交基（用于候选相关性估计）
        """
        A0 = self.basis.baseline().astype(np.float64)
        A = A0
        cols = []
        for p in parts:
            if p == "T2":
                cols.append(self.basis.T2()[:, None])
            elif p == "T3":
                cols.append(self.basis.T3())
            elif p == "T4":
                cols.append(self.basis.T4())
            elif p == "T5":
                cols.append(self.basis.T5())
            elif p.startswith("T6#"):
                tc_idx = int(p.split("#")[1])
                cols.append(self.basis.T6(tc_idx)[:, None])

        if cols:
            A = np.column_stack([A] + cols)

        # 附加子空间 Qadd（对 parts 列做 baseline 的正交补后 QR）
        if cols:
            B = np.column_stack(cols).astype(np.float64)
            Q0, _ = np.linalg.qr(A0)
            P0 = Q0 @ Q0.T
            Bp = B - P0 @ B
            try:
                Qadd, Radd = np.linalg.qr(Bp)
                if Radd.size:
                    diag = np.abs(np.diag(Radd))
                    keep = diag > 1e-10
                    Qadd = Qadd[:, :keep.sum()] if keep.any() else np.zeros((A.shape[0], 0))
                else:
                    Qadd = np.zeros((A.shape[0], 0))
            except np.linalg.LinAlgError:
                Qadd = np.zeros((A.shape[0], 0))
        else:
            Qadd = np.zeros((A.shape[0], 0))

        A = A.astype(np.float32 if self.cfg.use_float32 else np.float64)
        Qadd = Qadd.astype(np.float32 if self.cfg.use_float32 else np.float64)
        return A, Qadd

    # ---------- OLS ----------
    @staticmethod
    def _ols(y: np.ndarray, A: np.ndarray) -> Tuple[np.ndarray, float]:
        AtA = A.T @ A
        Aty = A.T @ y
        beta = np.linalg.lstsq(AtA, Aty, rcond=None)[0]
        resid = y - A @ beta
        RSS = float(resid.T @ resid)
        return beta, RSS

    @property
    def noise_model(self) -> str:
        return getattr(self.cfg, "noise_model", "ar1")

    # ---------- 物理解码 ----------
    def _decode_physics(self, beta: np.ndarray, parts: List[str]) -> Dict[str, object]:
        out = {
            "VLin": _safe(beta, 1, 0.0),
            "Acc": 0.0,
            "A1": 0.0, "A2": 0.0, "dA_dt": 0.0,
            "V1": _safe(beta, 1, 0.0), "V2": 0.0,
            "dV": 0.0, "dV1": 0.0, "dV2": 0.0,
            "Break_date": None,
        }
        ptr = 2
        if "T2" in parts:
            out["Acc"] = _safe(beta, ptr, 0.0); ptr += 1
        if "T3" in parts:
            a = _safe(beta, ptr, 0.0); b = _safe(beta, ptr + 1, 0.0)
            out["A1"] = float(math.hypot(a, b)); ptr += 2
        if "T4" in parts:
            a = _safe(beta, ptr, 0.0); b = _safe(beta, ptr + 1, 0.0)
            a2 = _safe(beta, ptr + 2, 0.0); b2 = _safe(beta, ptr + 3, 0.0)
            out["A1"] = float(math.hypot(a, b)); out["A2"] = float(math.hypot(a2, b2)); ptr += 4
        if "T5" in parts:
            a = _safe(beta, ptr, 0.0); b = _safe(beta, ptr + 1, 0.0)
            a1 = _safe(beta, ptr + 2, 0.0); b1 = _safe(beta, ptr + 3, 0.0)
            out["A1"] = float(math.hypot(a, b)); out["dA_dt"] = float(math.hypot(a1, b1)); ptr += 4
        ramps = [p for p in parts if p.startswith("T6#")]
        if len(ramps) == 1:
            gamma = _safe(beta, ptr, 0.0); ptr += 1
            out["dV"] = gamma; out["dV1"] = gamma
            out["V2"] = out["VLin"] + gamma
            tc_idx = int(ramps[0].split("#")[1])
            out["Break_date"] = pd.Timestamp(self.time_index[tc_idx]).strftime("%Y-%m-%d")
        elif len(ramps) == 2:
            g1 = _safe(beta, ptr, 0.0); g2 = _safe(beta, ptr + 1, 0.0); ptr += 2
            out["dV1"] = g1; out["dV2"] = g2
            out["dV"] = g1 + g2
            out["V2"] = out["VLin"] + out["dV"]
            t1 = int(ramps[0].split("#")[1]); t2 = int(ramps[1].split("#")[1])
            d1 = pd.Timestamp(self.time_index[t1]).strftime("%Y-%m-%d")
            d2 = pd.Timestamp(self.time_index[t2]).strftime("%Y-%m-%d")
            out["Break_date"] = f"{d1};{d2}"
        return out

    # ---------- 小工具 ----------
    @staticmethod
    def _safe_ratio(a: float, b: float) -> float:
        return a / b if (np.isfinite(a) and np.isfinite(b) and b > 0) else 1.0

    # ---------- 主入口（含 B-method、Top-K 预选、相对改进阈值） ----------
    def fit_point(self, y_m: np.ndarray, cluster_id: int, thresholds: Dict[str, float]) -> Dict[str, object]:
        y = np.asarray(y_m, dtype=np.float32 if self.cfg.use_float32 else np.float64)
        valid = np.isfinite(y)
        if valid.sum() < 6:
            return {
                "Model": "NA", "QC": "NA", "n_slips": 0, "p_pixel": 1.0, "q": 0, "T": int(valid.sum()),
                "RSS0": np.nan, "RSSH": np.nan, "RSS_raw": np.nan,
                "VLin": 0.0, "Acc": 0.0, "A1": 0.0, "A2": 0.0, "dA_dt": 0.0,
                "V1": 0.0, "V2": 0.0, "dV": 0.0, "dV1": 0.0, "dV2": 0.0, "Break_date": None,
                "OK": False
            }

        n_slips = self._detect_phase_slips(y)

        # 候选 tc：grid seeds ±halfwin
        ramp_ids = self.basis.ramp_candidates()

        # ---- Top-K 预选：对 ramp tc 用相关打分选前 K 个（显著提速）----
        if PRESELECT_K > 0 and len(ramp_ids) > PRESELECT_K:
            y0 = y - float(np.nanmean(y))
            scores = []
            for tc in ramp_ids:
                rcol = _ramp_column(self.t, float(self.t[tc]))
                scores.append((tc, abs(float(np.dot(y0, rcol)))))
            scores.sort(key=lambda x: x[1], reverse=True)
            ramp_ids = [tc for tc, _ in scores[:PRESELECT_K]]

        # 组合
        combos = self._enumerate_models(ramp_ids)
        combos = sorted(combos, key=lambda p: (0 if len(p) == 0 else 1, len(p)))

        # H0
        A0 = self.basis.baseline().astype(y.dtype)
        if self.cfg.use_gls and self.noise_model == "ar1":
            y0W, A0W, _  = _ar1_whiten(y, A0)
            beta0, RSS0 = self._ols(y0W, A0W)
        else:
            beta0, RSS0 = self._ols(y, A0)

        N = int(valid.sum()); p0 = A0.shape[1]
        dv_min = float(thresholds.get("dv_min", self.cfg.dv_min_mm_per_yr))

        # 收集候选
        cand = []  # dict(F,q,df2,feasible,parts,beta,RSS_raw,A,Qadd,pval)
        for parts in combos:
            A, Qadd = self._design_for_parts(parts)
            if self.cfg.use_gls and self.noise_model == "ar1":
                yW, AW, _ = _ar1_whiten(y, A)
                beta, RSS = self._ols(yW, AW)
            else:
                beta, RSS = self._ols(y, A)

            p = A.shape[1]; q = max(0, p - p0); df2 = max(N - p, 1)
            if q > 0 and N - p > 2 and Fdist is not None:
                # F 统计量
                F = ((RSS0 - RSS) / max(q, 1)) / (RSS / df2)
                # 只允许非负的 F
                F_clamped = max(float(F), 0.0)
                # 用 survival function：P(F > F_obs)，比 1-cdf 数值稳定得多
                pval = float(Fdist.sf(F_clamped, q, df2))
                # 防止得到 0，给一个非常小的下界，便于后续取 -log10 / 做 FDR
                pval = max(pval, np.finfo(float).tiny)
            else:
                F = 0.0; pval = 1.0

            feasible = True
            if any(x.startswith("T6#") for x in parts):
                phys_tmp = self._decode_physics(beta, parts)
                if abs(float(phys_tmp.get("dV", 0.0))) < dv_min:
                    feasible = False

            cand.append(dict(F=float(max(F,0.0)), q=int(q), df2=int(df2), feasible=bool(feasible),
                             parts=parts, beta=beta, RSS_raw=float(RSS), A=A, Qadd=Qadd, pval=float(pval)))

        # B-method：m_eff → c_q → R_H 最大
        chosen = None
        try:
            feas = [c for c in cand if c["feasible"] and c["q"] > 0 and c["F"] > 0]
            if feas and Fdist is not None:
                m = len(feas)
                R = np.eye(m, dtype=float)
                for i in range(m):
                    Qi = feas[i]["Qadd"]; ri = Qi.shape[1]
                    if ri == 0:
                        R[i,:] = 0.0; R[:,i] = 0.0; R[i,i] = 1.0
                        continue
                    for j in range(i+1, m):
                        Qj = feas[j]["Qadd"]; rj = Qj.shape[1]
                        if rj == 0: rho = 0.0
                        else:
                            Mij = Qi.T @ Qj
                            rho = float(np.sum(Mij**2) / float(min(ri, rj)))
                        R[i,j] = R[j,i] = np.clip(rho, 0.0, 1.0)

                tr = float(np.trace(R)); tr2 = float(np.sum(R*R))
                meff = tr*tr / max(tr2, 1e-8)
                meff = max(1.0, min(meff, float(m)))

                alpha0 = float(self.cfg.alpha0)
                pcrit = 1.0 - (1.0 - alpha0)**(1.0 / meff)

                RH = []
                for c in feas:
                    cq = float(Fdist.ppf(1.0 - pcrit, c["q"], c["df2"]))
                    cq = max(cq, 1e-12)
                    RH.append(c["F"] / cq)
                RH = np.asarray(RH); imax = int(np.argmax(RH))
                if RH[imax] > 1.0:
                    chosen = feas[imax]
                else:
                    chosen = None
            else:
                chosen = None
        except Exception:
            chosen = None

        # 相对改进阈值（硬门槛）：RSS0/RSS_raw - 1 ≥ δ
        if chosen is not None:
            rel_gain = self._safe_ratio(float(RSS0), float(chosen["RSS_raw"])) - 1.0
            if rel_gain < REL_IMP_THRESHOLD:
                chosen = None

        # 回退策略（B-method 不可用/未过阈值）：RSS_raw +（可选）penalty 最小
        if (chosen is None) or (chosen["q"] <= 0):
            best = {"score": float("inf"), "rec": None}
            for c in cand:
                has_ramp = any(x.startswith("T6#") for x in c["parts"])
                pen = self.cfg.ramp_extra_penalty * (1 if has_ramp else 0)  # 注意：m^2 量纲；建议=0
                if not c["feasible"] and has_ramp:
                    continue
                score = c["RSS_raw"] + pen
                if score < best["score"]:
                    best = {"score": score, "rec": c}
            chosen = best["rec"]

        # 输出
        if (chosen is None) or (chosen["q"] <= 0):
            name = "T1"; beta = np.array([0.0, 0.0], dtype=y.dtype)
            RSS_best = float(RSS0); A_best = A0; parts = []; pval = 1.0; q = 0
        else:
            name = "T1+" + "+".join(chosen["parts"]) if chosen["parts"] else "T1"
            beta = chosen["beta"]; RSS_best = chosen["RSS_raw"]; A_best = chosen["A"]; parts = chosen["parts"]
            pval = chosen.get("pval", 1.0); q = int(chosen.get("q", 0))

        phys = self._decode_physics(beta, parts)

        # 占位 QC（上层以“米”的阈值覆盖）
        dof = max(int(valid.sum()) - A_best.shape[1], 1)
        rmse = math.sqrt(max(RSS_best / dof, 0.0))
        QC_placeholder = "G" if rmse <= 6.0 else ("A" if rmse <= 12.0 else "R")

        out = {
            "Model": name,
            "QC": QC_placeholder,
            "n_slips": int(n_slips),
            "p_pixel": float(pval),
            "q": int(q),
            "T": int(valid.sum()),
            "RSS0": float(RSS0),
            "RSSH": float(RSS_best),      # 与老字段兼容；此处存放未加罚 RSS
            "RSS_raw": float(RSS_best),   # 同值，供上层使用
            "VLin": float(phys["VLin"]),
            "Acc": float(phys["Acc"]),
            "A1": float(phys["A1"]),
            "A2": float(phys["A2"]),
            "dA_dt": float(phys["dA_dt"]),
            "V1": float(phys["V1"]),
            "V2": float(phys["V2"]),
            "dV": float(phys["dV"]),
            "dV1": float(phys["dV1"]),
            "dV2": float(phys["dV2"]),
            "Break_date": phys["Break_date"],
            "OK": True,
        }
        return out
