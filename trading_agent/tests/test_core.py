import pytest
from trading_agent.agent import Agent
from trading_agent.broker import PaperBroker
from trading_agent.config import GateConfig, RiskLimits
from trading_agent.jev_schema import QUESTIONS, validate
from trading_agent.policy import gate, kelly_fraction
from trading_agent.review import brier, report
from trading_agent.risk import RiskManager
from trading_agent.state_engine import BookSnapshot, CausalityError, StateEngine


def snap(ts, mid=100.0, recv=None, spread=0.1):
    return BookSnapshot(ts, recv if recv is not None else ts + 5,
                        ((mid - spread / 2, 5.0), (mid - 1, 5.0)), ((mid + spread / 2, 3.0), (mid + 1, 3.0)))


def probs(direction="long", conf=0.9, q="2", regime="trending", risk="safe", toxic=False, ):
    def dist(opts, top, c):
        rest = (1 - c) / (len(opts) - 1)
        return {o: (c if o == top else rest) for o in opts}
    return {"regime": dist(QUESTIONS["regime"], regime, 0.9),
            "direction": dist(QUESTIONS["direction"], direction, conf),
            "toxic_flow": dist(QUESTIONS["toxic_flow"], "true" if toxic else "false", 0.9),
            "setup_quality": dist(QUESTIONS["setup_quality"], q, 0.9),
            "risk_state": dist(QUESTIONS["risk_state"], risk, 0.9)}


class FakeJev:
    def __init__(self, **kw): self.kw = kw
    def decide(self, _): return validate(probs(**self.kw))


def test_state_basic_and_small():
    e = StateEngine(); e.update_account(0, 1000)
    s = e.update(snap(1000))
    assert s.mid == 100.0 and s.spread_bps == pytest.approx(10.0)
    assert -1 <= s.imbalance <= 1 and s.imbalance > 0
    assert len(s.to_prompt()) / 4 < 400


def test_causality():
    e = StateEngine(); e.update(snap(1000))
    with pytest.raises(CausalityError): e.update(snap(1000))          # non-increasing
    with pytest.raises(CausalityError): e.update(snap(5000, recv=1000))  # from the future


def test_vol_and_drawdown():
    e = StateEngine()
    e.update_account(0, 1000)
    for i, m in enumerate([100, 101, 100, 102, 100]):
        s = e.update(snap(1000 + i, m))
    assert s.rv_bps > 0
    e.update_account(0, 900)
    assert e.update(snap(2000)).drawdown == pytest.approx(0.10)


def test_validate_rejects_bad():
    p = probs(); p["direction"]["long"] = 0.1
    with pytest.raises(ValueError): validate(p)


def test_gate_thresholds():
    cfg = GateConfig()
    g = lambda **kw: gate(validate(probs(**kw)), cfg)
    assert g() is not None
    assert g(conf=0.80) is None            # not strictly above 0.80
    assert g(q="1") is None
    assert g(risk="reduce") is None
    assert g(regime="crisis") is None
    assert g(toxic=True) is None
    assert g(direction="neutral") is None


def test_kelly_cap_and_negative_edge():
    assert kelly_fraction(0.4, 1.0) == 0.0
    cfg = GateConfig()
    i = gate(validate(probs(conf=0.95)), cfg)
    stop = 50.0
    # risk fraction must not exceed quarter of full Kelly (<= 0.25)
    assert i.frac_equity * stop / 1e4 <= 0.25


def test_risk_limits_and_killswitch(tmp_path):
    L = RiskLimits(kill_file=str(tmp_path / "KILL"))
    r = RiskManager(L, 1000, "d1")
    v = r.check(500, 0, 1000)
    assert v.allowed and v.notional == 100       # per-order cap 10%
    r.mark(840, "d1")                            # 16% drawdown
    assert r.killed
    assert not r.check(50, 0, 840).allowed
    assert r.check(-50, 100, 840).allowed        # reduce-only still allowed
    r.reset(); r.peak = 840
    (tmp_path / "KILL").write_text("x")
    assert not r.check(50, 0, 840).allowed


def test_daily_loss_latches():
    r = RiskManager(RiskLimits(max_drawdown=0.5), 1000, "d1")
    r.mark(960, "d1")
    assert r.killed


def test_agent_trades_then_kill_flattens(tmp_path):
    L = RiskLimits(kill_file=str(tmp_path / "KILL"))
    a = Agent(FakeJev(conf=0.95), PaperBroker(GateConfig(), 1000), GateConfig(), L, log_path=str(tmp_path / "d.jsonl"))
    rec = a.on_snapshot(snap(1000))
    assert rec["action"] == "trade" and a.broker.qty > 0
    (tmp_path / "KILL").write_text("x")
    rec = a.on_snapshot(snap(1001))
    assert rec["action"] == "flatten" and abs(a.broker.qty) < 1e-9


def test_low_conf_and_crisis_do_not_open(tmp_path):
    L = RiskLimits(kill_file=str(tmp_path / "KILL"))
    for kw in ({"conf": 0.5}, {"regime": "crisis", "conf": 0.95}):
        a = Agent(FakeJev(**kw), PaperBroker(GateConfig(), 1000), GateConfig(), L, log_path=str(tmp_path / "d.jsonl"))
        a.on_snapshot(snap(1000))
        assert a.broker.qty == 0


def test_jev_failure_is_fail_safe(tmp_path):
    class Boom:
        def decide(self, _): raise TimeoutError
    a = Agent(Boom(), PaperBroker(GateConfig(), 1000), GateConfig(), RiskLimits(kill_file=str(tmp_path / "K")),
              log_path=str(tmp_path / "d.jsonl"))
    assert a.on_snapshot(snap(1000))["action"] == "none"


def test_brier_and_report(tmp_path):
    assert brier([(1.0, 1), (0.0, 0)]) == 0
    assert brier([(0.9, 0)]) == pytest.approx(0.81)
    L = RiskLimits(kill_file=str(tmp_path / "K")); lp = str(tmp_path / "d.jsonl")
    a = Agent(FakeJev(conf=0.95), PaperBroker(GateConfig(), 1000), GateConfig(), L, log_path=lp)
    for i in range(30):
        a.on_snapshot(snap(1000 + i, 100 + i * 0.5))
    rep = report(lp, horizon=5)
    assert rep["scored"] > 0 and rep["brier"] == rep["brier"]


def test_time_and_stop_exits(tmp_path):
    L = RiskLimits(kill_file=str(tmp_path / "K"))
    cfg = GateConfig(max_hold_bars=3)
    a = Agent(FakeJev(conf=0.95), PaperBroker(cfg, 1000), cfg, L, log_path=None)
    assert a.on_snapshot(snap(1000))["action"] == "trade"
    acts = [a.on_snapshot(snap(1001 + i))["action"] for i in range(3)]
    assert acts[-1] == "exit" and a.broker.qty == 0            # time stop, no pyramiding before
    a2 = Agent(FakeJev(conf=0.95), PaperBroker(GateConfig(), 1000), GateConfig(), L, log_path=None)
    a2.on_snapshot(snap(1000, 100.0))
    r = a2.on_snapshot(snap(1001, 99.0))                          # -100 bps > 50 bps stop
    assert r["action"] == "exit" and r["reason"] == "stop"
