from agrilib import data as D, models as M, decision as DS


def test_pipeline():
    df = D.load()
    assert len(df) == 12 * 52
    bt = M.backtest(df, "production_mt")
    assert set(bt.model) == {"Holt-Winters", "Seasonal Naive"}
    clus, sil, k = M.cluster(M.province_features(df))
    sd = M.supply_demand(df, 8)
    dec = DS.build(sd, clus)
    assert dec.status.isin(["Surplus", "Deficit", "Balanced"]).all()
    assert "Priority" in DS.report_md(8, bt, dec) or "priority" in DS.report_md(8, bt, dec)
