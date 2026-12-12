"""
src/decision_engine.py
======================
Decision Engine — integrates TFT forecast, agentic planner, PPO policy,
and safety shield into one auditable decision cycle.

Each cycle produces a DecisionRecord with full provenance:
  actual_load → forecast_load → PlannerOutput → PPO action → ShieldResult → final_action → metrics

Writes JSONL audit logs to outputs/decision_logs/decision_{run_id}.jsonl
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Any

import numpy as np

from ppo_calibrated_env import build_ppo_observation
from serverless_simulator import (
    CAPACITY_PER_CONTAINER,
    COLD_START_LATENCY_MS,
    CPU_BASE,
    CPU_SLOPE,
    ENERGY_PER_CPU_PCT,
    ENERGY_PER_WARM,
    LATENCY_SLOPE_MS,
    WARM_LATENCY_BASE_MS,
    ServerlessSimulator,
)

log = logging.getLogger("decision.engine")

# ── DecisionRecord ─────────────────────────────────────────────────────────────

@dataclass
class DecisionRecord:
    correlation_id:   str
    timestamp_step:   int
    actual_load:      float
    forecast_load:    float

    # Planner fields
    planner_provider: str
    planner_action:   str
    planner_confidence: float
    planner_sla_risk: str
    planner_delta:    int
    planner_rationale: str
    planner_fallback: bool

    # PPO fields
    ppo_obs_vec:      List[float]
    ppo_action_int:   int
    ppo_action_str:   str

    # Shield fields
    shield_input_action: str
    shield_approved:     str
    shield_reason_code:  str
    shield_overridden:   bool
    shield_details:      str

    # Final outcome (from simulator step)
    final_action:     str
    latency_ms:       float
    energy_proxy:     float
    sla_violation:    bool
    warm_containers:  int
    cold_start_proxy: float

    # Optional feedback
    feedback_note:    str = ""


# ── DecisionEngine ─────────────────────────────────────────────────────────────

class DecisionEngine:
    """
    Integrates simulator, planner, PPO, and shield for one-cycle or full-trace decisions.

    Parameters
    ----------
    simulator     : ServerlessSimulator instance (reset externally before traces)
    planner_prov  : BasePlannerProvider  (LocalRuleProvider or OllamaProvider)
    ppo_model     : stable_baselines3 PPO model, or None to skip PPO
    shield        : SafetyShield instance
    run_id        : unique identifier for this run (used in log filename)
    log_dir       : directory for JSONL decision logs
    use_ppo       : if False, planner action is used directly (shield still applied)
    """

    SYSTEM_PROMPT = (
        "You are a serverless container management planner. "
        "Return ONLY valid JSON with keys: recommended_action, rationale, confidence, "
        "container_delta, expected_latency_ms, sla_risk."
    )

    PPO_ACTION_MAP = {
        0: "NO_OP", 1: "PREWARM", 2: "SCALE_OUT",
        3: "SCALE_IN", 4: "REUSE", 5: "TERMINATE_IDLE",
    }

    def __init__(
        self,
        simulator,
        planner_prov,
        shield,
        ppo_model=None,
        run_id: Optional[str] = None,
        log_dir: str = "outputs/decision_logs",
        use_ppo: bool = True,
    ):
        self.sim      = simulator
        self.planner  = planner_prov
        self.shield   = shield
        self.ppo      = ppo_model
        self.run_id   = run_id or str(uuid.uuid4())[:8]
        self.log_dir  = log_dir
        self.use_ppo  = use_ppo and (ppo_model is not None)
        self._records: List[DecisionRecord] = []

        os.makedirs(log_dir, exist_ok=True)
        self._log_path = os.path.join(log_dir, f"decision_{self.run_id}.jsonl")
        self._log_fh   = open(self._log_path, "w")

    # ── Public API ────────────────────────────────────────────────────────────

    def run_one_cycle(
        self,
        state_dict: dict,
        actual_load: float,
        forecast_load: float,
        step: int = 0,
    ) -> DecisionRecord:
        """
        Execute one full decision cycle.

        state_dict keys used:
          warm_containers, latency_ms, sla_target_ms, invocation_count, mean_duration_seconds
        """
        cid = str(uuid.uuid4())

        # ── 1. Build planner prompt ───────────────────────────────────────────
        warm = state_dict.get("warm_containers", 4)
        latency = state_dict.get("latency_ms", 0.0)
        sla_ms  = state_dict.get("sla_target_ms", 300.0)

        user_prompt = "\n".join([
            f"forecast_invocations={forecast_load:.2f}",
            f"current_capacity={warm * CAPACITY_PER_CONTAINER:.1f}",
            f"current_latency_ms={latency:.1f}",
            f"sla_ms={sla_ms:.1f}",
            f"warm_containers={warm}",
            f"cold_start_rate={state_dict.get('cold_start_proxy', 0.0):.3f}",
            f"capacity_limit=50",
        ])
        planner_result = self.planner.call(self.SYSTEM_PROMPT, user_prompt)

        if planner_result.plan_dict:
            planner_action    = planner_result.plan_dict["recommended_action"]
            planner_conf      = planner_result.plan_dict["confidence"]
            planner_risk      = planner_result.plan_dict["sla_risk"]
            planner_delta     = planner_result.plan_dict["container_delta"]
            planner_rationale = planner_result.plan_dict["rationale"]
        else:
            planner_action    = "NO_OP"
            planner_conf      = 0.5
            planner_risk      = "medium"
            planner_delta     = 0
            planner_rationale = "Planner unavailable; fallback to NO_OP"

        # ── 2. PPO action ─────────────────────────────────────────────────────
        ppo_action_int = -1
        ppo_action_str = "N/A"
        ppo_obs_vec: List[float] = []

        if self.use_ppo:
            try:
                obs = self._build_ppo_obs(state_dict, actual_load, forecast_load, step)
                ppo_obs_vec = obs.tolist()
                action_int, _ = self.ppo.predict(obs, deterministic=True)
                ppo_action_int = int(action_int)
                ppo_action_str = self.PPO_ACTION_MAP.get(ppo_action_int, "NO_OP")
            except Exception as e:
                log.warning("PPO predict failed: %s", e)
                ppo_action_str = planner_action

        # ── 3. Choose action to shield ────────────────────────────────────────
        # Priority: PPO (if enabled) > planner
        candidate = ppo_action_str if self.use_ppo else planner_action

        # ── 4. Safety shield ──────────────────────────────────────────────────
        shield_state = {
            "warm_containers": warm,
            "latency_ms":      latency,
            "sla_target_ms":   sla_ms,
            "step":            step,
        }
        shield_res = self.shield.validate(candidate, shield_state)
        final_action = shield_res.approved_action

        # ── 5. Apply action to simulator ──────────────────────────────────────
        sim_metrics = self._apply_action(final_action, actual_load, state_dict)

        # ── 6. Build record ───────────────────────────────────────────────────
        record = DecisionRecord(
            correlation_id=cid,
            timestamp_step=step,
            actual_load=float(actual_load),
            forecast_load=float(forecast_load),
            planner_provider=self.planner.name,
            planner_action=planner_action,
            planner_confidence=planner_conf,
            planner_sla_risk=planner_risk,
            planner_delta=planner_delta,
            planner_rationale=planner_rationale,
            planner_fallback=planner_result.fallback_used,
            ppo_obs_vec=ppo_obs_vec,
            ppo_action_int=ppo_action_int,
            ppo_action_str=ppo_action_str,
            shield_input_action=candidate,
            shield_approved=final_action,
            shield_reason_code=shield_res.reason_code,
            shield_overridden=shield_res.was_overridden,
            shield_details=shield_res.details,
            final_action=final_action,
            latency_ms=sim_metrics["latency_ms"],
            energy_proxy=sim_metrics["energy_proxy"],
            sla_violation=sim_metrics["sla_violation"],
            warm_containers=sim_metrics["warm_containers"],
            cold_start_proxy=sim_metrics["cold_start_proxy"],
        )

        self._records.append(record)
        self._write_record(record)
        return record

    def run_trace(
        self,
        actual_arr: List[float],
        forecast_arr: List[float],
        sla_target_ms: float = 200.0,
        initial_containers: int = 4,
    ) -> List[DecisionRecord]:
        """Run a full trace of N steps through the decision engine using shared simulator physics."""
        self.shield.reset()
        self.sim.reset()
        if hasattr(self.sim, "warm"):
            self.sim.warm = int(initial_containers)

        records = []
        warm = initial_containers
        prev_latency = 70.0
        prev_energy = warm * ENERGY_PER_WARM + CPU_BASE * ENERGY_PER_CPU_PCT
        prev_cold = 0.0
        steps_since_scale = 2
        ep_len = len(actual_arr)

        for step, (actual, forecast) in enumerate(zip(actual_arr, forecast_arr)):
            state_dict = {
                "warm_containers": warm,
                "latency_ms": prev_latency,
                "sla_target_ms": sla_target_ms,
                "energy_proxy": prev_energy,
                "cold_start_proxy": prev_cold,
                "forecast_load": float(forecast),
                "episode_len": ep_len,
                "steps_since_scale": steps_since_scale,
            }
            record = self.run_one_cycle(state_dict, actual, forecast, step=step)
            warm = record.warm_containers
            prev_latency = record.latency_ms
            prev_energy = record.energy_proxy
            prev_cold = record.cold_start_proxy
            if record.final_action in ("NO_OP", "REUSE"):
                steps_since_scale += 1
            else:
                steps_since_scale = 0
            records.append(record)

        return records

    def close(self):
        """Flush and close the JSONL log."""
        if self._log_fh and not self._log_fh.closed:
            self._log_fh.flush()
            self._log_fh.close()
        log.info("Decision log written: %s (%d records)", self._log_path, len(self._records))

    @property
    def records(self) -> List[DecisionRecord]:
        return list(self._records)

    @property
    def log_path(self) -> str:
        return self._log_path

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_ppo_obs(self, state_dict, actual, forecast, step) -> np.ndarray:
        """Build canonical 11-dim observation vector matching ppo_calibrated_env.py."""
        return build_ppo_observation(
            prev_load=float(actual),
            next_forecast=float(forecast),
            warm=int(state_dict.get("warm_containers", 4)),
            latency=float(state_dict.get("latency_ms", 70.0)),
            energy=float(state_dict.get("energy_proxy", 3.5)),
            cold_proxy=float(state_dict.get("cold_start_proxy", 0.0)),
            step_idx=int(step),
            episode_len=int(state_dict.get("episode_len", max(step + 1, 1))),
            steps_since_scale=int(state_dict.get("steps_since_scale", 2)),
            sla_ms=float(state_dict.get("sla_target_ms", 200.0)),
            max_containers=50,
        )

    def _apply_action(self, action: str, actual_load: float, state_dict: dict) -> dict:
        """Apply action via ServerlessSimulator (or identical fallback equations for stub)."""
        forecast_load = float(state_dict.get("forecast_load", actual_load))
        if hasattr(self.sim, "step"):
            m = self.sim.step(action, float(actual_load), forecast_load)
            return {
                "latency_ms": round(float(m.latency_ms), 2),
                "energy_proxy": round(float(m.energy_proxy), 4),
                "sla_violation": bool(m.sla_violation),
                "warm_containers": int(m.warm_containers),
                "cold_start_proxy": round(float(m.cold_start_proxy), 4),
            }

        warm = int(state_dict.get("warm_containers", 4))
        sla_ms = float(state_dict.get("sla_target_ms", 200.0))
        new_warm = max(1, min(50, warm + ServerlessSimulator.ACTION_DELTAS.get(action, 0)))
        capacity = new_warm * CAPACITY_PER_CONTAINER
        overload = max(0.0, float(actual_load) - capacity)
        cold_rate = min(1.0, overload / max(float(actual_load), 1.0))
        latency = WARM_LATENCY_BASE_MS + overload * LATENCY_SLOPE_MS + cold_rate * COLD_START_LATENCY_MS
        cpu = min(100.0, CPU_BASE + float(actual_load) * CPU_SLOPE)
        energy = new_warm * ENERGY_PER_WARM + cpu * ENERGY_PER_CPU_PCT

        return {
            "latency_ms": round(latency, 2),
            "energy_proxy": round(energy, 4),
            "sla_violation": latency > sla_ms,
            "warm_containers": new_warm,
            "cold_start_proxy": round(cold_rate, 4),
        }

    def _write_record(self, record: DecisionRecord) -> None:
        d = asdict(record)
        self._log_fh.write(json.dumps(d) + "\n")
        self._log_fh.flush()


# ── Minimal simulator stub for standalone use ──────────────────────────────────

class _SimulatorStub:
    """Stand-in when real ServerlessSimulator is unavailable."""
    mean_duration_seconds = 4.97
    def reset(self): pass
