"""
Scale-invariant Line-Graph L(G) builder for power grids.

Nodes: Active branches (switchable transmission lines + non-switchable transformers).
Edges: Bidirectional connections between branches sharing an active substation/bus,
       annotated with shared-bus AC voltage and reactive-reserve features.

All features are strictly scale-invariant (no bus IDs, no raw grid-size MW sums).
Feature indices are grouped into `DC_SAFE_FEATURE_INDICES` vs `AC_ONLY_FEATURE_INDICES`
so Phase 5 ablations can mask AC physics features without regenerating datasets.
"""

from __future__ import annotations

import copy
from collections import deque
import numpy as np
import pandapower as pp
import pandapower.topology as top
from scipy.sparse.linalg import spsolve

try:
    from sim.grids import V_MAX, V_MIN
except ModuleNotFoundError:
    from grids import V_MAX, V_MIN

NODE_FEATURE_NAMES = [
    # --- DC-available flow & thermal (0..2) ---
    "loading_norm",           # 0: loading_percent / 100
    "p_ratio",                # 1: |P_from| / S_max
    "headroom",               # 2: (100 - loading_percent) / 100
    # --- AC-only flow, voltage & reactive stress (3..13) ---
    "q_ratio",                # 3: |Q_from| / S_max
    "qp_ratio",               # 4: |Q_from| / (|P_from| + 1e-3)
    "i_ratio",                # 5: i_ka / max_i_ka
    "v_min_end",              # 6: min(Vm_from, Vm_to)
    "v_max_end",              # 7: max(Vm_from, Vm_to)
    "v_drop",                 # 8: |Vm_from - Vm_to|
    "va_diff_rad",            # 9: |Va_from - Va_to| in radians
    "v_margin",               # 10: min(Vm_from, Vm_to) - 0.90
    "end_q_reserve",          # 11: min endpoint generator Q reserve ratio
    "end_q_saturated",        # 12: 1 if any endpoint generator hit Q_max/Q_min
    "step0_ac_converged",     # 13: 1 if post-fault AC snapshot converged
    # --- Per-unit branch physics (14..19) ---
    "r_pu",                   # 14
    "x_pu",                   # 15
    "r_over_x",               # 16
    "b_pu",                   # 17
    "is_transformer",         # 18
    "is_switchable",          # 19
    # --- Local topology & fault context (20..24) ---
    "deg_norm",               # 20: (deg_from + deg_to) / 10
    "causes_step0_islanding", # 21: 1 if opening this line islands a bus
    "hop_to_fault_norm",      # 22: shortest bus-hop distance to faulted line(s) / 6
    "hop_to_bottleneck_norm", # 23: shortest bus-hop distance to peak loaded line / 6
    "lodf_to_bottleneck",     # 24: analytical DC LODF sensitivity toward bottleneck
]

AC_ONLY_FEATURE_INDICES = list(range(3, 14))
EDGE_FEATURE_NAMES = [
    "bus_vm_dev",       # 0: vm_pu - 1.0
    "bus_v_low_margin", # 1: vm_pu - 0.90
    "bus_v_high_margin",# 2: 1.10 - vm_pu
    "bus_q_reserve",    # 3: aggregate Q reserve ratio at bus
    "bus_q_saturated",  # 4: 1 if any generator at bus hit Q-limit
]


def _bfs_bus_distances(adj: dict[int, list[int]], sources: list[int], max_dist: int = 6) -> dict[int, int]:
    dist = {s: 0 for s in sources}
    q = deque(sources)
    while q:
        u = q.popleft()
        if dist[u] >= max_dist:
            continue
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _compute_bus_q_stats(net) -> tuple[dict[int, float], dict[int, float]]:
    """Return (bus_q_reserve_ratio, bus_q_saturated) for each bus."""
    q_reserve: dict[int, float] = {}
    q_sat: dict[int, float] = {}

    if len(net.gen) == 0 or not hasattr(net, "res_gen") or net.res_gen.empty:
        return q_reserve, q_sat

    for gid, row in net.gen.iterrows():
        if not row["in_service"]:
            continue
        b = int(row["bus"])
        qmax = float(row.get("max_q_mvar", np.nan))
        qmin = float(row.get("min_q_mvar", np.nan))
        qval = float(net.res_gen.at[gid, "q_mvar"]) if gid in net.res_gen.index else np.nan
        if np.isnan(qval) or np.isnan(qmax) or np.isnan(qmin) or (qmax - qmin) < 1e-3:
            res_ratio = 1.0
            sat = 0.0
        else:
            res_ratio = float(np.clip((qmax - qval) / (qmax - qmin), 0.0, 1.0))
            sat = 1.0 if (abs(qmax - qval) < 1e-2 or abs(qval - qmin) < 1e-2) else 0.0

        q_reserve[b] = min(q_reserve.get(b, 1.0), res_ratio)
        q_sat[b] = max(q_sat.get(b, 0.0), sat)

    return q_reserve, q_sat


def _compute_lodf_map(net, active_line_ids: list[int], bottleneck_lid: int | None) -> dict[int, float]:
    """Compute analytical DC LODF sensitivity of bottleneck line wrt each active line."""
    lodf_map: dict[int, float] = {}
    if bottleneck_lid is None:
        return lodf_map

    try:
        dc_net = copy.deepcopy(net)
        pp.rundcpp(dc_net)
        ppc = dc_net._ppc
        if ppc is None or "internal" not in ppc:
            return lodf_map
        from pandapower.pypower.makeBdc import makeBdc

        baseMVA = ppc["baseMVA"]
        bus = ppc["internal"]["bus"]
        branch = ppc["internal"]["branch"]
        slack_idx = int(np.where(bus[:, 1] == 3)[0][0])
        Bbus, Bf, _, _ = makeBdc(baseMVA, bus, branch)
        n_bus = Bbus.shape[0]
        keep = [i for i in range(n_bus) if i != slack_idx]
        B_red = Bbus[keep, :][:, keep].tocsc()

        line_lookup = dc_net._pd2ppc_lookups["branch"]["line"]
        m_row = int(line_lookup[bottleneck_lid])
        bf_m_full = Bf[m_row, :].toarray().ravel()
        ptdf_m = np.zeros(n_bus)
        ptdf_m[keep] = spsolve(B_red.T, bf_m_full[keep])

        for c in active_line_ids:
            if c == bottleneck_lid:
                lodf_map[c] = 0.0
                continue
            c_row = int(line_lookup[c])
            f_bus = int(branch[c_row, 0].real)
            t_bus = int(branch[c_row, 1].real)
            x_pu = float(branch[c_row, 3].real)
            if abs(x_pu) < 1e-9:
                continue
            b_c = 1.0 / x_pu
            rhs = np.zeros(n_bus)
            rhs[f_bus] += 1.0
            rhs[t_bus] -= 1.0
            theta = np.zeros(n_bus)
            theta[keep] = spsolve(B_red, rhs[keep])
            denom = 1.0 - b_c * (theta[f_bus] - theta[t_bus])
            if abs(denom) < 1e-3:
                continue
            lodf = (ptdf_m[f_bus] - ptdf_m[t_bus]) / denom
            lodf_map[c] = float(np.clip(lodf, -2.0, 2.0))
    except Exception:
        pass
    return lodf_map


def build_line_graph(base_net, fault_lines: list[int]) -> dict:
    """
    Build a scale-invariant Line-Graph L(G) representation of the post-fault grid.

    Returns a dictionary with:
      - x: np.ndarray [N_branches, 25] float32
      - edge_index: np.ndarray [2, E] int64
      - edge_attr: np.ndarray [E, 5] float32
      - line_ids: np.ndarray [N_branches] int64 (pandapower line idx for lines, -1 for trafos)
      - is_switchable: np.ndarray [N_branches] bool
      - causes_islanding: np.ndarray [N_branches] bool
      - step0_ac_converged: bool
    """
    net = copy.deepcopy(base_net)
    for lid in fault_lines:
        net.line.at[lid, "in_service"] = False

    # Run 1 post-fault AC snapshot (fallback to DC if Step-0 already diverges)
    ac_converged = True
    try:
        pp.runpp(net, enforce_q_lims=True, max_iteration=35)
    except Exception:
        ac_converged = False
        try:
            pp.rundcpp(net)
        except Exception:
            pass

    active_lines = [int(lid) for lid in net.line.index if net.line.at[lid, "in_service"]]
    active_trafos = [int(tid) for tid in net.trafo.index if net.trafo.at[tid, "in_service"]]

    # Build bus adjacency for hop-distance calculations
    adj: dict[int, list[int]] = {}
    bus_deg: dict[int, int] = {}
    for lid in active_lines:
        fb = int(net.line.at[lid, "from_bus"])
        tb = int(net.line.at[lid, "to_bus"])
        adj.setdefault(fb, []).append(tb)
        adj.setdefault(tb, []).append(fb)
        bus_deg[fb] = bus_deg.get(fb, 0) + 1
        bus_deg[tb] = bus_deg.get(tb, 0) + 1
    for tid in active_trafos:
        hb = int(net.trafo.at[tid, "hv_bus"])
        lb = int(net.trafo.at[tid, "lv_bus"])
        adj.setdefault(hb, []).append(lb)
        adj.setdefault(lb, []).append(hb)
        bus_deg[hb] = bus_deg.get(hb, 0) + 1
        bus_deg[lb] = bus_deg.get(lb, 0) + 1

    # Faulted buses & bottleneck line
    fault_buses = []
    for lid in fault_lines:
        fault_buses.append(int(base_net.line.at[lid, "from_bus"]))
        fault_buses.append(int(base_net.line.at[lid, "to_bus"]))
    dist_fault = _bfs_bus_distances(adj, fault_buses, max_dist=6)

    bottleneck_lid = None
    bottleneck_buses: list[int] = []
    if active_lines and hasattr(net, "res_line") and not net.res_line.empty:
        loads = net.res_line.loc[active_lines, "loading_percent"].dropna()
        if not loads.empty:
            bottleneck_lid = int(loads.idxmax())
            bottleneck_buses = [
                int(net.line.at[bottleneck_lid, "from_bus"]),
                int(net.line.at[bottleneck_lid, "to_bus"]),
            ]
    dist_bottleneck = _bfs_bus_distances(adj, bottleneck_buses, max_dist=6)

    bus_q_res, bus_q_sat = _compute_bus_q_stats(net) if ac_converged else ({}, {})
    lodf_map = _compute_lodf_map(base_net, active_lines, bottleneck_lid)

    # Pre-check which lines cause Step-0 islanding when opened
    islanding_map: dict[int, bool] = {}
    for lid in active_lines:
        net.line.at[lid, "in_service"] = False
        islanding_map[lid] = len(top.unsupplied_buses(net)) > 0
        net.line.at[lid, "in_service"] = True

    sn_mva = float(getattr(net, "sn_mva", 100.0))

    def _bus_v(b: int) -> tuple[float, float]:
        if ac_converged and hasattr(net, "res_bus") and b in net.res_bus.index:
            vm = float(net.res_bus.at[b, "vm_pu"])
            va = float(net.res_bus.at[b, "va_degree"])
            if np.isfinite(vm) and np.isfinite(va):
                return vm, va
        return (0.90 if not ac_converged else 1.0), 0.0

    nodes_x: list[list[float]] = []
    node_line_ids: list[int] = []
    node_switchable: list[bool] = []
    node_islanding: list[bool] = []
    bus_to_nodes: dict[int, list[int]] = {}

    # 1. Add active transmission line nodes
    for lid in active_lines:
        row = net.line.loc[lid]
        fb, tb = int(row["from_bus"]), int(row["to_bus"])
        idx = len(nodes_x)
        bus_to_nodes.setdefault(fb, []).append(idx)
        bus_to_nodes.setdefault(tb, []).append(idx)

        vm_f, va_f = _bus_v(fb)
        vm_t, va_t = _bus_v(tb)
        vn_kv = float(net.bus.at[fb, "vn_kv"])
        z_base = (vn_kv ** 2) / sn_mva
        length_km = float(row.get("length_km", 1.0))
        parallel = float(row.get("parallel", 1.0))

        r_pu = float(np.clip((float(row["r_ohm_per_km"]) * length_km / parallel) / max(z_base, 1e-6), 0.0, 2.0))
        x_pu = float(np.clip((float(row["x_ohm_per_km"]) * length_km / parallel) / max(z_base, 1e-6), 0.0, 2.0))
        r_over_x = float(np.clip(r_pu / max(x_pu, 1e-4), 0.0, 5.0))
        c_nf = float(row.get("c_nf_per_km", 0.0))
        b_pu = float(np.clip(2.0 * np.pi * 50.0 * (c_nf * 1e-9 * length_km * parallel) * z_base, 0.0, 2.0))

        max_i_ka = max(float(row["max_i_ka"]), 1e-4)
        s_max_mva = max(np.sqrt(3.0) * vn_kv * max_i_ka * parallel, 1e-3)

        if hasattr(net, "res_line") and lid in net.res_line.index:
            loading = float(np.nan_to_num(net.res_line.at[lid, "loading_percent"], nan=100.0))
            p_from = abs(float(np.nan_to_num(net.res_line.at[lid, "p_from_mw"], nan=0.0)))
            q_from = abs(float(np.nan_to_num(net.res_line.at[lid, "q_from_mvar"], nan=0.0)))
            i_ka = float(np.nan_to_num(net.res_line.at[lid, "i_ka"], nan=0.0))
        else:
            loading, p_from, q_from, i_ka = 100.0, 0.0, 0.0, 0.0

        loading_norm = float(np.clip(loading / 100.0, 0.0, 5.0))
        p_ratio = float(np.clip(p_from / s_max_mva, 0.0, 5.0))
        headroom = float(np.clip((100.0 - loading) / 100.0, -4.0, 1.0))
        q_ratio = float(np.clip(q_from / s_max_mva, 0.0, 5.0)) if ac_converged else 0.0
        qp_ratio = float(np.clip(q_from / (p_from + 1e-3), 0.0, 5.0)) if ac_converged else 0.0
        i_ratio = float(np.clip(i_ka / max_i_ka, 0.0, 5.0)) if ac_converged else loading_norm

        vmin_e = min(vm_f, vm_t)
        vmax_e = max(vm_f, vm_t)
        v_drop = abs(vm_f - vm_t)
        va_diff = abs(va_f - va_t) * np.pi / 180.0
        v_margin = vmin_e - V_MIN
        end_q_res = min(bus_q_res.get(fb, 1.0), bus_q_res.get(tb, 1.0))
        end_q_sat = max(bus_q_sat.get(fb, 0.0), bus_q_sat.get(tb, 0.0))

        deg_norm = (bus_deg.get(fb, 1) + bus_deg.get(tb, 1)) / 10.0
        is_isl = 1.0 if islanding_map[lid] else 0.0
        h_fault = min(dist_fault.get(fb, 6), dist_fault.get(tb, 6)) / 6.0
        h_bott = min(dist_bottleneck.get(fb, 6), dist_bottleneck.get(tb, 6)) / 6.0
        lodf_val = lodf_map.get(lid, 0.0)

        nodes_x.append([
            loading_norm, p_ratio, headroom,
            q_ratio, qp_ratio, i_ratio, vmin_e, vmax_e, v_drop, va_diff, v_margin,
            end_q_res, end_q_sat, 1.0 if ac_converged else 0.0,
            r_pu, x_pu, r_over_x, b_pu, 0.0, 1.0,
            deg_norm, is_isl, h_fault, h_bott, lodf_val,
        ])
        node_line_ids.append(lid)
        node_switchable.append(True)
        node_islanding.append(islanding_map[lid])

    # 2. Add active transformer nodes (non-switchable, preserves voltage-level connectivity)
    for tid in active_trafos:
        row = net.trafo.loc[tid]
        hb, lb = int(row["hv_bus"]), int(row["lv_bus"])
        idx = len(nodes_x)
        bus_to_nodes.setdefault(hb, []).append(idx)
        bus_to_nodes.setdefault(lb, []).append(idx)

        vm_h, va_h = _bus_v(hb)
        vm_l, va_l = _bus_v(lb)
        sn_tr = max(float(row.get("sn_mva", sn_mva)), 1e-3)
        vk_pct = float(row.get("vk_percent", 10.0))
        vkr_pct = float(row.get("vkr_percent", 0.5))
        r_pu = float(np.clip((vkr_pct / 100.0) * (sn_mva / sn_tr), 0.0, 2.0))
        z_pu = max((vk_pct / 100.0) * (sn_mva / sn_tr), r_pu + 1e-4)
        x_pu = float(np.clip(np.sqrt(max(z_pu ** 2 - r_pu ** 2, 1e-8)), 0.0, 2.0))
        r_over_x = float(np.clip(r_pu / max(x_pu, 1e-4), 0.0, 5.0))

        if hasattr(net, "res_trafo") and tid in net.res_trafo.index:
            loading = float(np.nan_to_num(net.res_trafo.at[tid, "loading_percent"], nan=50.0))
            p_hv = abs(float(np.nan_to_num(net.res_trafo.at[tid, "p_hv_mw"], nan=0.0)))
            q_hv = abs(float(np.nan_to_num(net.res_trafo.at[tid, "q_hv_mvar"], nan=0.0)))
        else:
            loading, p_hv, q_hv = 50.0, 0.0, 0.0

        loading_norm = float(np.clip(loading / 100.0, 0.0, 5.0))
        p_ratio = float(np.clip(p_hv / sn_tr, 0.0, 5.0))
        headroom = float(np.clip((100.0 - loading) / 100.0, -4.0, 1.0))
        q_ratio = float(np.clip(q_hv / sn_tr, 0.0, 5.0)) if ac_converged else 0.0
        qp_ratio = float(np.clip(q_hv / (p_hv + 1e-3), 0.0, 5.0)) if ac_converged else 0.0

        vmin_e = min(vm_h, vm_l)
        vmax_e = max(vm_h, vm_l)
        v_drop = abs(vm_h - vm_l)
        va_diff = abs(va_h - va_l) * np.pi / 180.0
        v_margin = vmin_e - V_MIN
        end_q_res = min(bus_q_res.get(hb, 1.0), bus_q_res.get(lb, 1.0))
        end_q_sat = max(bus_q_sat.get(hb, 0.0), bus_q_sat.get(lb, 0.0))
        deg_norm = (bus_deg.get(hb, 1) + bus_deg.get(lb, 1)) / 10.0
        h_fault = min(dist_fault.get(hb, 6), dist_fault.get(lb, 6)) / 6.0
        h_bott = min(dist_bottleneck.get(hb, 6), dist_bottleneck.get(lb, 6)) / 6.0

        nodes_x.append([
            loading_norm, p_ratio, headroom,
            q_ratio, qp_ratio, loading_norm, vmin_e, vmax_e, v_drop, va_diff, v_margin,
            end_q_res, end_q_sat, 1.0 if ac_converged else 0.0,
            r_pu, x_pu, r_over_x, 0.0, 1.0, 0.0,
            deg_norm, 1.0, h_fault, h_bott, 0.0,
        ])
        node_line_ids.append(-1)
        node_switchable.append(False)
        node_islanding.append(True)

    # 3. Build Line-Graph edges between branches sharing a bus
    src_list: list[int] = []
    dst_list: list[int] = []
    edge_attrs: list[list[float]] = []

    for b, incident_nodes in bus_to_nodes.items():
        if len(incident_nodes) < 2:
            continue
        vm_b, _ = _bus_v(b)
        e_feat = [
            vm_b - 1.0,
            vm_b - V_MIN,
            V_MAX - vm_b,
            bus_q_res.get(b, 1.0),
            bus_q_sat.get(b, 0.0),
        ]
        for i in range(len(incident_nodes)):
            for j in range(i + 1, len(incident_nodes)):
                u, v = incident_nodes[i], incident_nodes[j]
                src_list.extend([u, v])
                dst_list.extend([v, u])
                edge_attrs.extend([e_feat, e_feat])

    x_arr = np.nan_to_num(np.asarray(nodes_x, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
    edge_index_arr = (
        np.asarray([src_list, dst_list], dtype=np.int64)
        if src_list
        else np.zeros((2, 0), dtype=np.int64)
    )
    edge_attr_arr = (
        np.nan_to_num(np.asarray(edge_attrs, dtype=np.float32), nan=0.0)
        if edge_attrs
        else np.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    )

    return {
        "x": x_arr,
        "edge_index": edge_index_arr,
        "edge_attr": edge_attr_arr,
        "line_ids": np.asarray(node_line_ids, dtype=np.int64),
        "is_switchable": np.asarray(node_switchable, dtype=bool),
        "causes_islanding": np.asarray(node_islanding, dtype=bool),
        "step0_ac_converged": bool(ac_converged),
    }
