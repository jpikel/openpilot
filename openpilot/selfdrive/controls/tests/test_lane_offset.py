from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.lane_offset import (LaneOffset, LANE_OFFSET_MAX_CM, LOOKAHEAD_TIME, MAX_BIAS_LAT_ACCEL,
                                                          MAX_LEARNED, measure_lane_position, CURVE_GAIN_INIT,
                                                          CURVE_GAIN_MAX, MAX_CURVE_BIAS, CURVE_LAT_ACCEL)
import openpilot.selfdrive.controls.lib.lane_offset as lane_offset_mod

LaneChangeState = log.LaneChangeState


def settle(lo: LaneOffset, v_ego: float, lane_change_state=LaneChangeState.off, steps: int = 1000) -> float:
  bias = 0.0
  for _ in range(steps):
    bias = lo.update(True, v_ego, lane_change_state)
  return bias


class TestLaneOffset:
  def test_zero_offset_is_noop(self):
    assert settle(LaneOffset(), 25.0) == 0.0

  def test_positive_offset_steers_right(self):
    # openpilot curvature is positive to the right
    lo = LaneOffset()
    lo.update_param(20)
    bias = settle(lo, 25.0)
    assert bias > 0
    assert abs(bias * 25.0 ** 2 - 2 * 0.20 / LOOKAHEAD_TIME ** 2) < 1e-3

    lo.update_param(-20)
    assert settle(lo, 25.0) < 0

  def test_param_is_clipped(self):
    lo = LaneOffset()
    lo.update_param(10_000)
    assert lo.offset_cm == LANE_OFFSET_MAX_CM
    lo.update_param(None)
    assert lo.offset_cm == 0

  def test_disabled_inactive_lane_change_and_low_speed(self):
    lo = LaneOffset()
    lo.update_param(30)
    settle(lo, 25.0)
    assert lo.update(False, 25.0, LaneChangeState.off) == 0.0
    assert lo.filter.x == 0.0

    assert abs(settle(lo, 25.0, LaneChangeState.laneChangeStarting)) < 1e-6
    assert abs(settle(lo, 2.0)) < 1e-6

  def test_ramps_in(self):
    lo = LaneOffset()
    lo.update_param(30)
    first = lo.update(True, 25.0, LaneChangeState.off)
    assert 0 < first < settle(lo, 25.0) * 0.05


# Personal: auto-center tests
def make_model(y_left=-1.8, y_right=1.8, prob=0.9, std=0.1, stds=True):
  def line(y):
    return SimpleNamespace(x=[0.0, 10.0, 50.0], y=[y, y, y])
  return SimpleNamespace(laneLines=[line(-5.0), line(y_left), line(y_right), line(5.0)],
                         laneLineProbs=[0.9, prob, prob, 0.9],
                         laneLineStds=[0.1, std, std, 0.1] if stds else [])


def make_model_at(pos, width=3.6, prob=0.9):
  # car at `pos` right of center: lane edges relative to the car
  return make_model(-width / 2 - pos, width / 2 - pos, prob)


def learn(lo, model, steps=1000, v_ego=25.0, **kw):
  for _ in range(steps):
    lo.update(True, v_ego, LaneChangeState.off, model, kw.get("steering_pressed", False), kw.get("auto_center", True))
  return lo.learned


class TestMeasureLanePosition:
  def test_centered(self):
    assert abs(measure_lane_position(make_model())) < 1e-9

  def test_sign_and_value(self):
    # car 0.3 m right of center: lines are further left of the car
    assert abs(measure_lane_position(make_model_at(0.3)) - 0.3) < 1e-9
    assert abs(measure_lane_position(make_model_at(-0.3)) + 0.3) < 1e-9

  def test_interpolates_at_zero(self):
    m = make_model()
    m.laneLines[1] = SimpleNamespace(x=[0.0, 10.0], y=[-1.5, -2.5])
    m.laneLines[2] = SimpleNamespace(x=[0.0, 10.0], y=[2.1, 2.1])
    assert abs(measure_lane_position(m) + 0.3) < 1e-9

  def test_invalid(self):
    assert measure_lane_position(make_model(prob=0.5)) is None
    assert measure_lane_position(make_model(std=0.3)) is None
    assert measure_lane_position(make_model(-1.0, 1.0)) is None  # too narrow
    assert measure_lane_position(make_model(-3.0, 3.0)) is None  # too wide
    assert measure_lane_position(make_model(std=0.3, stds=False)) is not None


class TestAutoCenterIntegrator:
  def test_learns_right_when_left_of_center(self):
    lo = LaneOffset()
    assert learn(lo, make_model_at(-0.3), 100) > 0
    lo = LaneOffset()
    assert learn(lo, make_model_at(0.3), 100) < 0

  def test_off_stays_zero(self):
    lo = LaneOffset()
    assert learn(lo, make_model_at(-0.3), 100, auto_center=False) == 0.0

  def test_offset_is_target(self):
    lo = LaneOffset()
    lo.update_param(30)
    assert learn(lo, make_model_at(0.3), 100) == pytest.approx(0.0, abs=1e-6)  # already at target

  def test_freezes(self):
    m = make_model_at(-0.3)
    base = LaneOffset()
    learn(base, m, 100)
    start = base.learned
    assert start > 0

    for kwargs in ({"steering_pressed": True}, {"v_ego": 8.0}):
      lo = LaneOffset()
      lo.learned = start
      learn(lo, m, 100, **kwargs)
      assert lo.learned == start

    lo = LaneOffset()
    lo.learned = start
    for _ in range(100):
      lo.update(True, 25.0, LaneChangeState.laneChangeStarting, m, False, True)
    assert lo.learned == start

    for bad in (make_model_at(-0.3, prob=0.3), make_model_at(-1.2)):  # unreliable, |err| > 1 m
      lo = LaneOffset()
      lo.learned = start
      learn(lo, bad, 100)
      assert lo.learned == start

    lo = LaneOffset()
    lo.learned = start
    for _ in range(100):
      lo.update(False, 25.0, LaneChangeState.off, m, False, True)
    assert lo.learned == start  # kept while inactive

  def test_freezes_while_lane_widens(self):
    # an exit lane forming on the right moves the measured center right; don't chase it
    lo = LaneOffset()
    learn(lo, make_model_at(0.0), 1000)
    assert lo.learned == 0.0
    for i in range(300):
      width = 3.6 + 0.6 * i / 300
      learn(lo, make_model_at(-(width - 3.6) / 2, width), 1)
    assert lo.learned < 0.01

  def test_clip(self):
    lo = LaneOffset()
    lo.learned = MAX_LEARNED - 1e-6
    learn(lo, make_model_at(-0.9), 1000)
    assert lo.learned == MAX_LEARNED
    lo.learned = -MAX_LEARNED + 1e-6
    learn(lo, make_model_at(0.9), 1000)
    assert lo.learned == -MAX_LEARNED

  def test_total_bias_capped(self):
    lo = LaneOffset()
    lo.update_param(50)  # ff = 0.25
    lo.learned = MAX_LEARNED
    bias = settle_model(lo, make_model_at(0.5), 25.0)
    assert abs(bias * 25.0 ** 2 - MAX_BIAS_LAT_ACCEL) < 1e-3


def settle_model(lo, model, v_ego, steps=1000):
  bias = 0.0
  for _ in range(steps):
    bias = lo.update(True, v_ego, LaneChangeState.off, model, False, True)
  return bias


def simulate(v, lookahead, offset_cm=0, bias=-0.3, duration=60.0, invalid_after=None):
  """Kinematic car in a 3.6 m lane (center y=0, +y right). The 'model' is pure pursuit toward a line `bias` m
  from center (negative = left), the lane lines are drawn from the true lane edges."""
  lo = LaneOffset()
  lo.update_param(offset_cm)
  y = bias  # starts on the model's line
  psi = 0.0
  max_pos = -9.0
  frozen_learned = None
  L = v * lookahead
  n = int(duration / DT_CTRL)
  for i in range(n):
    t = i * DT_CTRL
    invalid = invalid_after is not None and t >= invalid_after
    model = make_model_at(y, prob=0.3 if invalid else 0.9)
    if invalid and frozen_learned is None:
      frozen_learned = lo.learned
    kappa = 2.0 * (bias - (y + L * psi)) / L ** 2
    kappa += lo.update(True, v, LaneChangeState.off, model, False, True)
    psi += v * kappa * DT_CTRL
    y += v * psi * DT_CTRL
    max_pos = max(max_pos, y)
  return y, max_pos, lo.learned, frozen_learned


class TestAutoCenterClosedLoop:
  def test_centers_at_25(self):
    pos, max_pos, learned, _ = simulate(25.0, 2.0)
    assert abs(pos) < 0.05
    assert max_pos < 0.1
    assert learned > 0

  def test_offset_20cm(self):
    pos, _, _, _ = simulate(25.0, 2.0, offset_cm=20)
    assert abs(pos - 0.20) < 0.05

  def test_other_speeds_and_lookaheads(self):
    for v, la in ((12.0, 2.0), (25.0, 1.5), (25.0, 3.0), (12.0, 1.5), (12.0, 3.0)):
      pos, max_pos, _, _ = simulate(v, la)
      assert abs(pos) < 0.06, (v, la, pos)
      assert max_pos < 0.2, (v, la, max_pos)  # integrator overshoots a bit more with a long lookahead

  def test_frozen_when_lines_invalid(self):
    _, _, learned, frozen = simulate(25.0, 2.0, invalid_after=40.0)
    assert frozen is not None and frozen > 0
    assert learned == frozen


# Personal: curve term tests
def curve_step(lo, model, lat_accel, v_ego=30.0, steps=1, **kw):
  bias = 0.0
  for _ in range(steps):
    bias = lo.update(True, v_ego, kw.get("lane_change_state", LaneChangeState.off), model, kw.get("steering_pressed", False),
                     kw.get("auto_center", True), lat_accel / v_ego ** 2)
  return bias * v_ego ** 2


class TestAutoCenterCurve:
  def test_pushes_outward_immediately(self):
    # right curve (positive lat accel): bias is to the left, and there on the first frame
    assert curve_step(LaneOffset(), make_model_at(0.0), 1.5) == pytest.approx(-CURVE_GAIN_INIT * 1.5, abs=1e-3)
    assert curve_step(LaneOffset(), make_model_at(0.0), -1.5) == pytest.approx(CURVE_GAIN_INIT * 1.5, abs=1e-3)

  def test_gone_when_curve_ends(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), -1.5, steps=1000)
    assert abs(curve_step(lo, make_model_at(0.0), 0.0)) < 1e-6

  def test_off_without_auto_center_and_in_lane_change(self):
    assert curve_step(LaneOffset(), make_model_at(0.0), 1.5, auto_center=False) == 0.0
    assert curve_step(LaneOffset(), make_model_at(0.0), 1.5, lane_change_state=LaneChangeState.laneChangeStarting) == 0.0

  def test_capped(self):
    lo = LaneOffset()
    lo.curve_gain = CURVE_GAIN_MAX
    assert curve_step(lo, make_model_at(0.0), 3.0) == pytest.approx(-MAX_CURVE_BIAS, abs=1e-3)
    assert curve_step(lo, make_model_at(0.0), -3.0) == pytest.approx(MAX_CURVE_BIAS, abs=1e-3)

  def test_slow_term_does_not_wind_up_in_curve(self):
    # car on the inside of a left curve: the slow term must stay put, only the curve gain moves
    lo = LaneOffset()
    curve_step(lo, make_model_at(-0.4), -1.5, steps=2000)
    assert lo.learned == 0.0
    assert lo.curve_gain > CURVE_GAIN_INIT

  def test_gain_learning_direction(self):
    for lat_accel in (1.5, -1.5):
      inside = 0.4 if lat_accel > 0 else -0.4
      lo = LaneOffset()
      curve_step(lo, make_model_at(inside), lat_accel, steps=500)
      assert lo.curve_gain > CURVE_GAIN_INIT
      lo = LaneOffset()
      curve_step(lo, make_model_at(-inside), lat_accel, steps=500)
      assert lo.curve_gain < CURVE_GAIN_INIT

  def test_gain_clipped_and_frozen(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.9), 1.5, steps=20000)
    assert lo.curve_gain == CURVE_GAIN_MAX
    curve_step(lo, make_model_at(-0.9), 1.5, steps=20000)
    assert lo.curve_gain == 0.0

    lo = LaneOffset()
    curve_step(lo, make_model_at(0.4), 1.5, steps=500, steering_pressed=True)
    curve_step(lo, make_model_at(0.4, prob=0.3), 1.5, steps=500)
    assert lo.curve_gain == CURVE_GAIN_INIT
    assert lo.learned == 0.0

  def test_no_learning_gap(self):
    # every lat accel feeds one of the two learners
    assert CURVE_LAT_ACCEL <= lane_offset_mod.STRAIGHT_LAT_ACCEL


# Personal: curve release tests
class TestCurveRelease:
  def test_full_while_building_and_holding(self):
    lo = LaneOffset()
    for i in range(300):  # ramp in over 3 s
      bias = curve_step(lo, make_model_at(0.0), 1.5 * (i + 1) / 300)
    assert bias == pytest.approx(-CURVE_GAIN_INIT * 1.5, abs=1e-3)
    # noisy steady curve: +-7% around the peak keeps it full
    for i in range(500):
      la = 1.5 if i % 2 else 1.3
      bias = curve_step(lo, make_model_at(0.0), la)
    assert bias == pytest.approx(-CURVE_GAIN_INIT * la, abs=1e-3)

  def test_releases_while_unwinding(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), 1.5, steps=500)
    biases = []
    for i in range(300):  # unwind over 3 s
      la = 1.5 * (1 - (i + 1) / 300)
      biases.append((la, curve_step(lo, make_model_at(0.0), la)))
    # at half the peak the bias is well under half of what a held gain would give
    mid = min(biases, key=lambda x: abs(x[0] - 0.75))
    assert abs(mid[1]) < 0.5 * CURVE_GAIN_INIT * 0.75
    # all but gone well before the curve ends
    low = min(biases, key=lambda x: abs(x[0] - 0.4))
    assert abs(low[1]) < 0.1 * CURVE_GAIN_INIT * 0.4

  def test_new_curve_other_direction_is_full(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), 1.5, steps=500)
    assert curve_step(lo, make_model_at(0.0), -0.8) == pytest.approx(CURVE_GAIN_INIT * 0.8, abs=1e-3)

  def test_new_curve_same_direction_after_straight(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), 1.5, steps=500)
    curve_step(lo, make_model_at(0.0), 0.05, steps=3000)  # 30 s of straight road, the peak decays
    curve_step(lo, make_model_at(0.0), 1.0, steps=1)
    assert curve_step(lo, make_model_at(0.0), 1.0) == pytest.approx(-CURVE_GAIN_INIT * 1.0, abs=1e-3)

  def test_peak_reset_on_disengage(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), 1.5, steps=500)
    lo.update(False, 30.0, LaneChangeState.off)
    assert curve_step(lo, make_model_at(0.0), 0.6) == pytest.approx(-CURVE_GAIN_INIT * 0.6, abs=1e-3)

  def test_gain_does_not_learn_while_unwinding(self):
    lo = LaneOffset()
    curve_step(lo, make_model_at(0.0), 1.5, steps=500)
    curve_step(lo, make_model_at(0.0), 1.1)
    gain = lo.curve_gain  # below 80% of the peak: releasing
    for i in range(200):  # car outside on the way out of a right curve (inside = right = +)
      curve_step(lo, make_model_at(-0.4), 1.1 * (1 - (i + 1) / 200) + 0.01)
    assert lo.curve_gain == gain


def simulate_curve(release=True, peak_la=1.5, v=30.0, hold=6.0):
  """Kinematic car following a right curve (ramp 3 s, hold, ramp 3 s) with a model that feeds forward the road and
  pure-pursuits back to center. Returns lane positions (+ = right = inside) over time."""
  lo = LaneOffset()
  y = psi = 0.0
  L = v * 2.0
  ramp = 3.0
  total = 2 * ramp + hold + 8.0
  out = []
  for i in range(int(total / DT_CTRL)):
    t = i * DT_CTRL
    road_la = peak_la * float(np.interp(t, [0, ramp, ramp + hold, 2 * ramp + hold], [0, 1, 1, 0]))
    road_k = road_la / v ** 2
    # heading relative to the road
    model_k = road_k + 2.0 * (0.0 - (y + L * psi)) / L ** 2
    k = model_k + lo.update(True, v, LaneChangeState.off, make_model_at(y), False, True, model_k)
    if not release:
      lo.curve_peak = 0.0  # pins the release at 1.0 (old behaviour)
    psi += v * (k - road_k) * DT_CTRL
    y += v * psi * DT_CTRL
    out.append((t, y))
  return out


class TestCurveReleaseClosedLoop:
  def test_less_outside_at_exit(self):
    end = 2 * 3.0 + 6.0
    def mean_pos_through_exit(traj):  # from the start of the unwind to 2 s after the curve
      ys = [y for t, y in traj if end - 3.0 <= t <= end + 2.0]
      return sum(ys) / len(ys)
    new = mean_pos_through_exit(simulate_curve(True))
    old = mean_pos_through_exit(simulate_curve(False))
    assert old < 0  # the held bias leaves the car outside (+ = inside of this right curve)
    # this kinematic model pulls back to its line faster than the real one, so the gain here is small (logs: the exit
    # drift grows with the outward bias applied through the curve, -0.46/-0.62 correlation on drives 6c/6d)
    assert new > old, (new, old)
