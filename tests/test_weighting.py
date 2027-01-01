"""Sanity test for within-race Dragon Boat weighting (controls for wind/water depth)."""

from apps.dragon_boat.weighting import compute_heat_weights


def test_within_race_weighting() -> None:
    # 16th IDBF World Championships 500m Grand Final example times
    heat = {
        "USA": "1:56.382",
        "Canada": "1:57.120",
        "Australia": "2:00.704",
        "Germany": "2:02.150",
    }
    res = compute_heat_weights(heat)
    assert res["USA"].importance_weight > res["Canada"].importance_weight
    assert res["Canada"].importance_weight > res["Australia"].importance_weight
    assert res["USA"].delta_vs_median_sec < 0
    assert res["Germany"].delta_vs_median_sec > 0
    for team, r in res.items():
        print(f"{team:10s} | {r.finish_time_sec:7.3f}s | delta={r.delta_vs_median_sec:+6.3f}s | z={r.z_score:+5.2f} | weight={r.importance_weight:.2f}x")


if __name__ == "__main__":
    test_within_race_weighting()
