"""Panel motoru icin istatistiksel dogruluk testleri.  Calistirma: python -m pytest tests -q"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panel import causality, coint, dynamic, engine, models  # noqa: E402
from panel.prepare import Panel  # noqa: E402


def _panel(N=12, T=30, seed=1, kind="rw", k=2, scale=None):
    r = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        s = 1.0 if scale is None else scale[i]
        x = np.cumsum(r.standard_normal((T, k)), 0)
        if kind == "rw":
            y = np.cumsum(r.standard_normal(T))
        elif kind == "coint":
            y = i + x.sum(1) + r.standard_normal(T) * .5
        else:
            x = r.standard_normal((T, k)); y = i + .5 * x.sum(1) + r.standard_normal(T)
        for t in range(T):
            rows.append([f"u{i:02d}", 2000 + t, s * y[t], *x[t]])
    xs = [f"x{j}" for j in range(k)]
    return Panel(pd.DataFrame(rows, columns=["id", "yil", "y"] + xs), "id", "yil", "y", xs)


def _units(p):
    return [(g["y"].to_numpy(), g[p.indep].to_numpy()) for _, g in p.df.groupby("id")]


def test_pedroni_olcekten_bagimsiz():
    a = coint._pedroni_raw(_units(_panel()))
    b = coint._pedroni_raw(_units(_panel(scale=np.geomspace(.01, 100, 12))))
    for key in ("panel_v", "panel_rho", "panel_pp", "panel_adf", "group_rho", "group_pp", "group_adf"):
        assert np.isclose(a[key], b[key], rtol=1e-6), key


def test_pedroni_esbutunlesmeyi_bulur():
    r = coint.pedroni(_panel(kind="coint"), reps=150)
    assert r["nSignificant"] >= 6


def test_kao_boyutu_makul():
    rej = np.mean([coint.kao(_panel(N=25, T=30, seed=s))["sig"] for s in range(200)])
    assert rej < 0.20, rej


def test_hausman_pozitif_ve_tam_sd():
    p = _panel(kind="iid", N=30, T=12)
    h = models.fit_all(p)[0]["hausman"]
    assert h["df"] == len(p.indep) and h["stat"] >= 0 and not h["psdWarning"]


def test_hausman_boyut_ve_guc():
    def veri(korelasyon, s):
        r = np.random.default_rng(s); a = r.standard_normal(40); rows = []
        for i in range(40):
            x = r.standard_normal(10) + korelasyon * a[i]
            y = a[i] + x + r.standard_normal(10)
            rows += [[f"u{i}", t, y[t], x[t]] for t in range(10)]
        return Panel(pd.DataFrame(rows, columns=["id", "yil", "y", "x"]), "id", "yil", "y", ["x"])
    f = lambda c: np.mean([models.fit_all(veri(c, s))[0]["hausman"]["p"] < .05 for s in range(60)])
    assert f(0.0) < 0.15
    assert f(1.0) > 0.90


def test_nedensellik_i1_seride_fark_alir():
    p = _panel(kind="rw")
    r = causality.run_all(p, orders={v: "I(1)" for v in p.vars})
    assert set(r["differenced"]) == set(p.vars)
    d = causality.run_all(p)
    assert d["differenced"] == []


def test_nedensellik_boyutu():
    rej = []
    for s in range(40):
        p = _panel(kind="rw", N=20, T=30, seed=s, k=1)
        r = causality.dumitrescu_hurlin(p, "x0", "y", 1, {"y": True, "x0": True})
        rej.append(r["sig"])
    assert np.mean(rej) < 0.15


def test_gmm_dogru_aralik():
    r = np.random.default_rng(0); rows = []
    for i in range(150):
        a = r.standard_normal(); x = r.standard_normal(12); y = [a * 2]
        for t in range(1, 12):
            y.append(a + .5 * y[-1] + x[t] + r.standard_normal())
        rows += [[f"u{i}", t, y[t], x[t]] for t in range(12)]
    p = Panel(pd.DataFrame(rows, columns=["id", "yil", "y", "x"]), "id", "yil", "y", ["x"])
    g = dynamic.arellano_bond(p)
    assert abs(g["persistence"] - .5) < .15 and g["persistenceOk"]
    assert g["ar"][0]["stat"] < 0 and g["ar"][0]["ok"]
    assert g["sargan"]["p"] > 0.001


def test_tum_moduller_ve_metin():
    p = _panel(kind="coint", N=10, T=25)
    df = p.df.rename(columns={"y": "lnY", "x0": "lnX"})
    mods = dict.fromkeys(["descriptives", "basic", "diagnostics", "unitroot", "cointegration",
                          "causality", "dynamic"], True)
    for veri in (df, df.drop(df.index[[3, 40]])):          # dengeli ve dengesiz
        res = engine.analyze({"data": veri.to_dict("records"), "idVar": "id", "timeVar": "yil",
                              "depVar": "lnY", "indepVars": ["lnX", "x1"], "modules": mods,
                              "options": {"precision": "fast"}})
        assert res["ok"] and not res["errors"], res["errors"]
        assert "yol açmaktadır" not in res["narrative"]["model"]


def test_sabit_etkiler_F_serbestlik_derecesi():
    """F istatistigi yalnizca egim katsayilarini sinar; pay sd'si k olmalidir."""
    from scipy import stats
    rng = np.random.default_rng(5)
    rows = []
    for i in range(12):
        a = rng.normal()
        for t in range(15):
            x1, x2 = rng.normal(size=2)
            rows.append({"id": f"u{i}", "yil": 2000 + t, "x1": x1, "x2": x2,
                         "y": a + 0.1 * x1 + rng.normal()})
    r = engine.analyze({"data": rows, "idVar": "id", "timeVar": "yil", "depVar": "y",
                        "indepVars": ["x1", "x2"],
                        "modules": dict(descriptives=False, basic=True, diagnostics=False,
                                        unitroot=False, cointegration=False,
                                        causality=False, dynamic=False), "options": {}})
    fe = r["basic"]["fe"]
    assert fe["dfModel"] == 2
    assert abs(stats.f.sf(fe["F"], 2, fe["dfResid"]) - fe["pF"]) < 1e-3
