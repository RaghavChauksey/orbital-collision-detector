"""FastAPI endpoint tests using TestClient and isolated fixture data."""

import pandas as pd
from fastapi.testclient import TestClient

import config
from api.main import app
from src.ingest import parse_tle_file

SAMPLE_TLE = config.TEST_FIXTURES_DIR / "sample.tle"


def _seed_app_state():
    cat = parse_tle_file(SAMPLE_TLE, source_group="stations").head(4)
    row_a = cat.iloc[0]
    row_b = cat.iloc[1]
    events = pd.DataFrame(
        [
            {
                "event_id": "W1_A_B",
                "window_id": "W1",
                "norad_a": int(row_a["norad_id"]),
                "name_a": str(row_a["name"]),
                "type_a": "station",
                "norad_b": int(row_b["norad_id"]),
                "name_b": str(row_b["name"]),
                "type_b": "debris",
                "tca_utc": "2026-12-19T14:00:00+00:00",
                "coarse_miss_km": 3.2,
                "miss_distance_km": 2.4,
                "relative_velocity_km_s": 10.5,
                "crossing_angle_deg": 92.0,
                "alt_a_km": 415.0,
                "alt_b_km": 416.0,
                "ecc_a": 0.0005,
                "ecc_b": 0.0012,
                "inc_a_deg": 51.6,
                "inc_b_deg": 53.0,
                "mean_motion_a": 15.5,
                "mean_motion_b": 15.4,
                "tle_age_a_days": 0.4,
                "tle_age_b_days": 1.1,
                "pos_a_x": 4000.0,
                "pos_a_y": 3000.0,
                "pos_a_z": 4500.0,
                "pos_b_x": 4001.5,
                "pos_b_y": 3001.0,
                "pos_b_z": 4501.2,
                "pc_proxy": 1.2e-5,
                "risk_score": 0.91,
                "high_risk": 1,
                "_tca_dt": pd.Timestamp("2026-12-19T14:00:00Z"),
            },
            {
                "event_id": "W1_A_C",
                "window_id": "W1",
                "norad_a": int(cat.iloc[0]["norad_id"]),
                "name_a": str(cat.iloc[0]["name"]),
                "type_a": "station",
                "norad_b": int(cat.iloc[2]["norad_id"]),
                "name_b": str(cat.iloc[2]["name"]),
                "type_b": "payload",
                "tca_utc": "2026-12-19T16:00:00+00:00",
                "coarse_miss_km": 14.5,
                "miss_distance_km": 13.8,
                "relative_velocity_km_s": 6.2,
                "crossing_angle_deg": 48.0,
                "alt_a_km": 415.0,
                "alt_b_km": 428.0,
                "ecc_a": 0.0005,
                "ecc_b": 0.0009,
                "inc_a_deg": 51.6,
                "inc_b_deg": 51.9,
                "mean_motion_a": 15.5,
                "mean_motion_b": 15.48,
                "tle_age_a_days": 0.4,
                "tle_age_b_days": 0.8,
                "pos_a_x": -3000.0,
                "pos_a_y": 5000.0,
                "pos_a_z": 3100.0,
                "pos_b_x": -3008.0,
                "pos_b_y": 5005.0,
                "pos_b_z": 3107.0,
                "pc_proxy": 1.0e-9,
                "risk_score": 0.18,
                "high_risk": 0,
                "_tca_dt": pd.Timestamp("2026-12-19T16:00:00Z"),
            },
        ]
    )
    app.state.model_bundle = None
    app.state.model_name = "test_stub"
    app.state.events_df = events
    app.state.catalog_df = cat
    app.state.catalog_index = {int(r.norad_id): r for r in cat.itertuples(index=False)}
    return int(row_a["norad_id"])


def test_health_endpoint():
    with TestClient(app) as client:
        _seed_app_state()
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["events_count"] == 2
        assert body["catalog_count"] == 4

        # Fails loudly (503) when runtime catalog is empty/missing
        app.state.catalog_df = pd.DataFrame()
        bad = client.get("/health")
        assert bad.status_code == 503


def test_conjunctions_filters_and_validation():
    with TestClient(app) as client:
        _seed_app_state()
        resp = client.get("/conjunctions", params={"min_risk": 0.5, "object_type": "debris"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["items"][0]["event_id"] == "W1_A_B"

        bad = client.get("/conjunctions", params={"object_type": "asteroid"})
        assert bad.status_code == 422

        bad_risk = client.get("/conjunctions", params={"min_risk": 1.5})
        assert bad_risk.status_code == 422


def test_risk_ranking_and_object_detail():
    with TestClient(app) as client:
        norad_a = _seed_app_state()
        ranking = client.get("/risk-ranking", params={"top_k": 1})
        assert ranking.status_code == 200
        assert len(ranking.json()["items"]) == 1
        assert ranking.json()["items"][0]["risk_score"] == 0.91

        obj = client.get(f"/object/{norad_a}", params={"include_orbit": True, "orbit_minutes": 20})
        assert obj.status_code == 200
        payload = obj.json()
        assert payload["norad_id"] == norad_a
        assert payload["conjunction_count"] == 2
        assert len(payload["orbit_track"]) >= 5

        missing = client.get("/object/999999999")
        assert missing.status_code == 404


def test_materials_and_custom_object_crud(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CUSTOM_OBJECTS_JSON_PATH", tmp_path / "custom_objects.json")
    with TestClient(app) as client:
        _seed_app_state()
        app.state.custom_objects = []

        resp = client.get("/materials", params={"limit": 10})
        assert resp.status_code == 200
        assert resp.json()["total"] == 4

        created = client.post(
            "/custom-objects",
            json={
                "name": "My Demo CubeSat",
                "object_type": "custom",
                "height_km": 420.0,
                "speed_km_s": 7.66,
                "inclination_deg": 51.6,
                "radius_m": 8.0,
            },
        )
        assert created.status_code == 201
        body = created.json()
        assert body["name"] == "My Demo CubeSat"
        assert body["is_custom"] is True
        assert 0.0 <= body["collision_prob"] <= 1.0

        after = client.get("/materials", params={"limit": 10})
        assert after.json()["custom_count"] == 1
        assert after.json()["items"][0]["name"] == "My Demo CubeSat"

        deleted = client.delete(f"/custom-objects/{body['id']}")
        assert deleted.status_code == 200
        assert deleted.json()["remaining"] == 0

        missing_del = client.delete("/custom-objects/does-not-exist")
        assert missing_del.status_code == 404


def test_model_metrics_endpoint():
    with TestClient(app) as client:
        _seed_app_state()
        resp = client.get("/model-metrics")
        assert resp.status_code == 200
        assert isinstance(resp.json(), dict)


def test_catalog_search_and_pair_analysis():
    with TestClient(app) as client:
        _seed_app_state()
        res = client.get("/catalog-search", params={"limit": 10})
        assert res.status_code == 200
        items = res.json()
        assert len(items) == 4

        a_id = items[0]["norad_id"]
        b_id = items[1]["norad_id"]

        same = client.post("/pair-analysis", json={"norad_a": a_id, "norad_b": a_id, "hours": 6})
        assert same.status_code == 422

        pair = client.post("/pair-analysis", json={"norad_a": a_id, "norad_b": b_id, "hours": 6})
        assert pair.status_code == 200
        body = pair.json()
        assert body["miss_distance_km"] >= 0.0
        assert 0.0 <= body["pc_proxy"] <= 1.0
        assert len(body["orbit_a"]) >= 10
        assert len(body["orbit_b"]) >= 10
        assert body["over_region"]
