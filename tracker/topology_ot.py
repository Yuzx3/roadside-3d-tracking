"""Reliability-aware anchor-conditioned partial Gromov--UOT.

This module is strictly online: it consumes predicted track states, detections
from the current frame, and anchors produced by already accepted associations.
No future frame, ground truth, or appearance embedding is accessed.

The relaxed objective used by :func:`solve_topology_uot` is

    <C_u + lambda_a C_a + lambda_g C_g(P), P>
      + epsilon H(P) + tau KL(P1 || a) + tau KL(P^T1 || b),

where the reliability masses ``a`` and ``b`` are allowed to be destroyed by
the unbalanced marginal penalties.  A rejection-aware one-to-one projection
turns the soft plan into tracker updates.  The implementation is deliberately
NumPy-only except for the final linear assignment.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


EPS = 1e-12
FORBIDDEN = 1e6


@dataclass
class TopologyOTResult:
    matches: list
    transport: np.ndarray
    final_cost: np.ndarray
    graph_cost: np.ndarray
    confidence: np.ndarray
    row_residual: Optional[np.ndarray] = None
    col_residual: Optional[np.ndarray] = None


def bipartite_components(valid_mask):
    """Return connected (track indices, detection indices) of a sparse mask."""
    valid = np.asarray(valid_mask, dtype=bool)
    seen_t, seen_d, components = set(), set(), []
    for start in np.flatnonzero(valid.any(axis=1)):
        start = int(start)
        if start in seen_t:
            continue
        queue_t, queue_d = [start], []
        comp_t, comp_d = set(), set()
        while queue_t or queue_d:
            while queue_t:
                ti = queue_t.pop()
                if ti in seen_t:
                    continue
                seen_t.add(ti)
                comp_t.add(ti)
                for di in np.flatnonzero(valid[ti]):
                    di = int(di)
                    if di not in seen_d:
                        queue_d.append(di)
            while queue_d:
                di = queue_d.pop()
                if di in seen_d:
                    continue
                seen_d.add(di)
                comp_d.add(di)
                for ti in np.flatnonzero(valid[:, di]):
                    ti = int(ti)
                    if ti not in seen_t:
                        queue_t.append(ti)
        components.append((sorted(comp_t), sorted(comp_d)))
    return components


def solve_componentwise_topology_uot(unary_cost, anchor_cost, valid_mask,
                                     track_xy, det_xy, track_mass, det_mass, cfg):
    """Solve each bipartite component independently and map indices back."""
    unary_cost = np.asarray(unary_cost, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    all_matches = []
    for component_id, (track_indices, det_indices) in enumerate(
            bipartite_components(valid_mask)):
        local_index = np.ix_(track_indices, det_indices)
        local_cfg = dict(cfg)
        # Pairwise distance structure is permutation-symmetric for 2x2; a
        # genuine higher-order Gromov signal requires at least three nodes.
        relational = len(track_indices) >= 3 and len(det_indices) >= 3
        if not relational:
            local_cfg["W_GRAPH"] = 0.0
        result = solve_topology_uot(
            unary_cost[local_index], np.asarray(anchor_cost)[local_index],
            valid_mask[local_index], np.asarray(track_xy)[track_indices],
            np.asarray(det_xy)[det_indices], np.asarray(track_mass)[track_indices],
            np.asarray(det_mass)[det_indices], local_cfg,
        )
        for item in result.matches:
            mapped = dict(item)
            mapped["track_idx"] = int(track_indices[item["track_idx"]])
            mapped["det_idx"] = int(det_indices[item["det_idx"]])
            mapped["component_id"] = int(component_id)
            mapped["component_tracks"] = len(track_indices)
            mapped["component_detections"] = len(det_indices)
            mapped["relational_component"] = relational
            all_matches.append(mapped)
    return all_matches


def _positive_mass(mass):
    """Return positive reliability mass without forcing equal total mass."""
    mass = np.asarray(mass, dtype=np.float64).reshape(-1)
    if mass.size == 0:
        return mass
    mass = np.clip(mass, EPS, None)
    # A mean of one makes tau comparable between scenes while preserving the
    # source/target total-mass imbalance required by partial matching.
    return mass / max(float(mass.mean()), EPS)


def unbalanced_sinkhorn(cost, valid_mask, source_mass, target_mass, cfg):
    """Generalised Sinkhorn iterations for KL-relaxed marginals.

    Invalid edges receive zero kernel mass.  Unlike balanced Sinkhorn, source
    and target masses are not normalised to the same sum; uncertain objects can
    therefore remain unmatched rather than forcing an identity switch.
    """
    epsilon = max(float(cfg.get("EPSILON", 0.07)), 1e-4)
    tau_source = max(float(cfg.get("TAU_SOURCE", cfg.get("TAU", 0.65))), 1e-4)
    tau_target = max(float(cfg.get("TAU_TARGET", cfg.get("TAU", 0.65))), 1e-4)
    iterations = max(int(cfg.get("SINKHORN_ITERS", 50)), 1)
    cost = np.asarray(cost, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    a, b = _positive_mass(source_mass), _positive_mass(target_mass)
    if cost.size == 0 or not valid.any():
        return np.zeros_like(cost)

    finite = cost[valid]
    offset = float(finite.min()) if finite.size else 0.0
    log_kernel = -np.clip((cost - offset) / epsilon, 0.0, 80.0)
    kernel = np.exp(log_kernel) * valid
    power_a = tau_source / (tau_source + epsilon)
    power_b = tau_target / (tau_target + epsilon)
    u, v = np.ones_like(a), np.ones_like(b)
    for _ in range(iterations):
        u = np.power(a / np.maximum(kernel @ v, EPS), power_a)
        v = np.power(b / np.maximum(kernel.T @ u, EPS), power_b)
    plan = (u[:, None] * kernel) * v[None, :]
    plan[~valid] = 0.0
    return plan


def _pairwise_scene_metric(xy, sensor_xy, distance_scale, radial_scale, bearing_scale):
    """Roadside-specific pairwise metric in Cartesian and polar coordinates."""
    xy = np.asarray(xy, dtype=np.float64)
    sensor_xy = np.asarray(sensor_xy, dtype=np.float64).reshape(1, 2)
    vector = xy - sensor_xy
    radius = np.linalg.norm(vector, axis=1)
    bearing = np.arctan2(vector[:, 1], vector[:, 0])
    euclidean = np.linalg.norm(xy[:, None] - xy[None, :], axis=2) / max(distance_scale, EPS)
    radial = np.abs(radius[:, None] - radius[None, :]) / max(radial_scale, EPS)
    angle = bearing[:, None] - bearing[None, :]
    angle = np.abs((angle + np.pi) % (2.0 * np.pi) - np.pi) / max(bearing_scale, EPS)
    return np.clip(0.50 * euclidean + 0.30 * radial + 0.20 * angle, 0.0, 2.0)


def relational_distortion(track_xy, det_xy, plan, cfg):
    """First variation of a squared partial Gromov discrepancy."""
    sensor_xy = [float(cfg.get("SENSOR_X", 0.0)), float(cfg.get("SENSOR_Y", 0.0))]
    track_metric = _pairwise_scene_metric(
        track_xy, sensor_xy,
        float(cfg.get("GRAPH_DISTANCE_SCALE", 10.0)),
        float(cfg.get("GRAPH_RADIAL_SCALE", 10.0)),
        float(cfg.get("GRAPH_BEARING_SCALE", np.pi / 3.0)),
    )
    det_metric = _pairwise_scene_metric(
        det_xy, sensor_xy,
        float(cfg.get("GRAPH_DISTANCE_SCALE", 10.0)),
        float(cfg.get("GRAPH_RADIAL_SCALE", 10.0)),
        float(cfg.get("GRAPH_BEARING_SCALE", np.pi / 3.0)),
    )
    row_mass, col_mass = plan.sum(axis=1), plan.sum(axis=0)
    total = max(float(plan.sum()), EPS)
    distortion = (
        ((track_metric ** 2) @ row_mass)[:, None]
        + ((det_metric ** 2) @ col_mass)[None, :]
        - 2.0 * track_metric @ plan @ det_metric.T
    )
    return np.clip(distortion / (4.0 * total), 0.0, 1.0)


def hard_relational_distortion(mapping, track_xy, det_xy, cfg):
    """Squared scene-metric distortion of a projected one-to-one matching."""
    pairs = [(int(i), int(j)) for i, j in enumerate(mapping) if int(j) >= 0]
    if len(pairs) < 2:
        return 0.0
    track_indices = [pair[0] for pair in pairs]
    det_indices = [pair[1] for pair in pairs]
    sensor_xy = [float(cfg.get("SENSOR_X", 0.0)), float(cfg.get("SENSOR_Y", 0.0))]
    track_metric = _pairwise_scene_metric(
        np.asarray(track_xy)[track_indices], sensor_xy,
        float(cfg.get("GRAPH_DISTANCE_SCALE", 10.0)),
        float(cfg.get("GRAPH_RADIAL_SCALE", 10.0)),
        float(cfg.get("GRAPH_BEARING_SCALE", np.pi / 3.0)),
    )
    det_metric = _pairwise_scene_metric(
        np.asarray(det_xy)[det_indices], sensor_xy,
        float(cfg.get("GRAPH_DISTANCE_SCALE", 10.0)),
        float(cfg.get("GRAPH_RADIAL_SCALE", 10.0)),
        float(cfg.get("GRAPH_BEARING_SCALE", np.pi / 3.0)),
    )
    off_diagonal = ~np.eye(len(pairs), dtype=bool)
    return float(np.mean((track_metric[off_diagonal] - det_metric[off_diagonal]) ** 2))


def _transport_confidence(plan):
    """Symmetric conditional confidence, invariant to global plan scale."""
    row = np.maximum(plan.sum(axis=1, keepdims=True), EPS)
    col = np.maximum(plan.sum(axis=0, keepdims=True), EPS)
    return np.sqrt(np.clip((plan / row) * (plan / col), 0.0, 1.0))


def _partial_projection(cost, valid, gate, reject_cost):
    """One-to-one projection with explicit source and target rejection."""
    n_row, n_col = cost.shape
    size = n_row + n_col
    augmented = np.full((size, size), FORBIDDEN, dtype=np.float64)
    augmented[:n_row, :n_col] = np.where(valid, cost, FORBIDDEN)
    augmented[np.arange(n_row), n_col + np.arange(n_row)] = reject_cost
    augmented[n_row + np.arange(n_col), np.arange(n_col)] = reject_cost
    augmented[n_row:, n_col:] = 0.0
    rows, columns = linear_sum_assignment(augmented)
    mapping = np.full(n_row, -1, dtype=int)
    for row, column in zip(rows, columns):
        if row < n_row and column < n_col and valid[row, column] and cost[row, column] <= gate:
            mapping[row] = column
    return mapping


def solve_topology_uot(unary_cost, anchor_cost, valid_mask, track_xy, det_xy,
                       track_mass, det_mass, cfg):
    """Solve anchor-conditioned partial Gromov--UOT and return hard matches."""
    unary_cost = np.clip(np.asarray(unary_cost, dtype=float), 0.0, 1.0)
    anchor_cost = np.clip(np.asarray(anchor_cost, dtype=float), 0.0, 1.0)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    n_track, n_det = unary_cost.shape
    empty = TopologyOTResult(
        [], np.zeros((n_track, n_det)), np.ones((n_track, n_det)),
        np.zeros((n_track, n_det)), np.zeros((n_track, n_det)),
        np.ones(n_track), np.ones(n_det),
    )
    if n_track == 0 or n_det == 0 or not valid_mask.any():
        return empty

    active_t = np.flatnonzero(valid_mask.any(axis=1))
    active_d = np.flatnonzero(valid_mask.any(axis=0))
    index = np.ix_(active_t, active_d)
    valid = valid_mask[index]
    unary, anchor = unary_cost[index], anchor_cost[index]
    txy, dxy = np.asarray(track_xy)[active_t], np.asarray(det_xy)[active_d]
    tmass = _positive_mass(np.asarray(track_mass)[active_t])
    dmass = _positive_mass(np.asarray(det_mass)[active_d])

    raw_unary = max(float(cfg.get("W_UNARY", 0.50)), 0.0)
    raw_anchor = max(float(cfg.get("W_ANCHOR", 0.30)), 0.0)
    raw_graph = max(float(cfg.get("W_GRAPH", 0.20)), 0.0)
    # Anchor reliability rises smoothly with the number of verified anchors.
    anchor_count = max(float(cfg.get("EFFECTIVE_ANCHOR_COUNT", 0.0)), 0.0)
    anchor_reliability = 1.0 - np.exp(-anchor_count / max(float(cfg.get("ANCHOR_SATURATION", 3.0)), EPS))
    effective_anchor = raw_anchor * anchor_reliability
    base_total = max(raw_unary + effective_anchor, EPS)
    base = (raw_unary * unary + effective_anchor * anchor) / base_total
    # Controlled ablation: identical support and anchor-conditioned base cost,
    # but no transport, plan bonus, or transport-confidence rejection.
    # Explicit dummy assignments permit both tracks and detections to abstain.
    if str(cfg.get("SOLVER", "uot")).lower() == "hungarian_reject":
        if raw_graph > EPS:
            raise ValueError("hungarian_reject requires W_GRAPH=0")
        gate = float(cfg.get("MATCH_COST_GATE", 0.48))
        mapping = _partial_projection(
            base, valid, gate,
            gate * float(cfg.get("UNMATCHED_COST_RATIO", 0.50)),
        )
        matches = []
        for i, j in enumerate(mapping):
            if j < 0:
                continue
            matches.append({
                "track_idx": int(active_t[i]), "det_idx": int(active_d[j]),
                "cost": float(base[i, j]), "unary_cost": float(unary[i, j]),
                "anchor_cost": float(anchor[i, j]), "graph_cost": 0.0,
                "confidence": None, "margin": None, "transport_mass": None,
                "solver": "hungarian_reject",
            })
        full_cost = np.full((n_track, n_det), FORBIDDEN)
        full_cost[index] = base
        zeros = np.zeros((n_track, n_det))
        return TopologyOTResult(matches, zeros.copy(), full_cost,
                                zeros.copy(), zeros.copy())
    graph_weight = raw_graph / max(raw_unary + raw_anchor + raw_graph, EPS)
    graph_weight *= min(1.0, min(len(active_t), len(active_d)) / 3.0)

    # The graph term is a trust-region residual over the identical no-graph
    # UOT baseline.  This makes W_GRAPH=0 a strict one-factor ablation.
    base_plan = unbalanced_sinkhorn(base, valid, tmass, dmass, cfg)
    graph = relational_distortion(txy, dxy, base_plan, cfg)
    fused = base.copy()
    for _ in range(max(int(cfg.get("OUTER_ITERS", 4)), 1)):
        if graph_weight <= EPS:
            break
        updated = (1.0 - graph_weight) * base + graph_weight * graph
        updated[~valid] = FORBIDDEN
        if np.max(np.abs(updated[valid] - fused[valid])) <= float(cfg.get("OUTER_TOL", 1e-4)):
            fused = updated
            break
        fused = updated
        plan = unbalanced_sinkhorn(fused, valid, tmass, dmass, cfg)
        graph = relational_distortion(txy, dxy, plan, cfg)

    plan = unbalanced_sinkhorn(fused, valid, tmass, dmass, cfg)
    confidence = _transport_confidence(plan)
    assignment_cost = fused - float(cfg.get("PLAN_BONUS", 0.10)) * confidence
    assignment_cost[~valid] = FORBIDDEN
    gate = float(cfg.get("MATCH_COST_GATE", 0.48))
    reject_cost = gate * float(cfg.get("UNMATCHED_COST_RATIO", 0.50))
    # First, no-graph UOT selects the partial source/target support.  The graph
    # may only permute identities inside those equal-cardinality sets; it can
    # never create or delete a match.
    base_confidence = _transport_confidence(base_plan)
    base_assignment_cost = base - float(cfg.get("PLAN_BONUS", 0.10)) * base_confidence
    base_assignment_cost[~valid] = FORBIDDEN
    base_mapping = _partial_projection(base_assignment_cost, valid, gate, reject_cost)
    mapping = base_mapping.copy()
    plan, confidence, fused = base_plan, base_confidence, base
    graph_applied = False
    graph_proposed = False
    structure_gain = None
    base_regret = None
    base_pairs = [(i, int(j)) for i, j in enumerate(base_mapping) if j >= 0]
    if graph_weight > EPS and len(base_pairs) >= 2:
        selected_tracks = np.asarray([i for i, _ in base_pairs], dtype=int)
        selected_dets = np.asarray([j for _, j in base_pairs], dtype=int)
        local = assignment_cost[np.ix_(selected_tracks, selected_dets)].copy()
        feasible = valid[np.ix_(selected_tracks, selected_dets)]
        feasible &= fused[np.ix_(selected_tracks, selected_dets)] <= gate
        local[~feasible] = FORBIDDEN
        rows, columns = linear_sum_assignment(local)
        if (len(rows) == len(base_pairs)
                and np.all(local[rows, columns] < FORBIDDEN)):
            proposal = base_mapping.copy()
            proposal[selected_tracks[rows]] = selected_dets[columns]
            graph_proposed = not np.array_equal(proposal, base_mapping)
            if graph_proposed:
                graph_pairs = [(i, int(j)) for i, j in enumerate(proposal) if j >= 0]
                graph_structure = hard_relational_distortion(proposal, txy, dxy, cfg)
                base_structure = hard_relational_distortion(base_mapping, txy, dxy, cfg)
                graph_base_cost = float(np.mean([base[i, j] for i, j in graph_pairs]))
                baseline_cost = float(np.mean([base[i, j] for i, j in base_pairs]))
                structure_gain = float(base_structure - graph_structure)
                base_regret = float(graph_base_cost - baseline_cost)
                graph_applied = (
                    structure_gain >= float(cfg.get("MIN_GRAPH_STRUCTURE_GAIN", 0.005))
                    and base_regret <= float(cfg.get("MAX_GRAPH_BASE_REGRET", 0.03))
                )
                if graph_applied:
                    mapping = proposal
                    plan = unbalanced_sinkhorn(fused, valid, tmass, dmass, cfg)
                    confidence = _transport_confidence(plan)

    min_conf = float(cfg.get("MIN_TRANSPORT_CONFIDENCE", 0.30))
    min_margin = float(cfg.get("MIN_CONFIDENCE_MARGIN", 0.06))
    matches = []
    for i, j in enumerate(mapping):
        if j < 0 or fused[i, j] > gate:
            continue
        conf = float(confidence[i, j])
        alternatives = np.sort(confidence[i, valid[i]])[::-1]
        margin = conf - (float(alternatives[1]) if alternatives.size > 1 else 0.0)
        if conf < min_conf or margin < min_margin:
            continue
        matches.append({
            "track_idx": int(active_t[i]), "det_idx": int(active_d[j]),
            "cost": float(fused[i, j]), "confidence": conf, "margin": margin,
              "unary_cost": float(unary[i, j]), "anchor_cost": float(anchor[i, j]),
              "graph_cost": float(graph[i, j]), "transport_mass": float(plan[i, j]),
              "track_mass": float(tmass[i]), "det_mass": float(dmass[j]),
              "graph_proposed": graph_proposed,
              "graph_applied": bool(graph_applied),
              "graph_structure_gain": structure_gain,
              "graph_base_regret": base_regret,
          })

    full_plan = np.zeros((n_track, n_det))
    full_cost = np.ones((n_track, n_det)) * FORBIDDEN
    full_graph = np.zeros((n_track, n_det))
    full_conf = np.zeros((n_track, n_det))
    full_plan[index], full_cost[index] = plan, fused
    full_graph[index], full_conf[index] = graph, confidence
    row_residual = np.maximum(np.asarray(track_mass, dtype=float) - full_plan.sum(axis=1), 0.0)
    col_residual = np.maximum(np.asarray(det_mass, dtype=float) - full_plan.sum(axis=0), 0.0)
    return TopologyOTResult(
        matches, full_plan, full_cost, full_graph, full_conf, row_residual, col_residual
    )
