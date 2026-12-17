"""The whole loop, small: train a few iterations, export, evaluate, serve. Catches a broken trainer."""

import json

from fastapi.testclient import TestClient

from robogym.evaluate import evaluate, load_policy
from robogym.ppo import TrainConfig, train
from robogym.robot import load_robot
from robogym.server import create_app
from robogym.tasks import load_task


def test_train_export_evaluate(crab_mini, tmp_path):
    run = tmp_path / "smoke"
    onnx = train(TrainConfig(robot=crab_mini, task="stand", run=str(run), n_worlds=32, iterations=2,
                             eval_every=2))
    assert onnx.exists() and (run / "model.pt").exists()
    meta = json.loads((run / "policy.json").read_text())
    robot = load_robot(crab_mini)
    assert meta["joints"] == robot.joints and meta["model_hash"] == robot.model_hash
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 2 and "eval" in history[-1]
    report = evaluate(robot, load_task("stand"), load_policy(onnx), seconds=3.0, worlds_per=4)
    assert report["commands"][0]["label"] == "stand" and len(report["joints"]) == robot.n


def test_dashboard_serves_and_lists_options():
    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    options = client.get("/api/options").json()
    assert "crab-mini" in options["robots"] and "walk" in options["tasks"]
    assert isinstance(client.get("/api/runs").json(), list)
    assert client.get("/api/runs/no-such-run").status_code == 404
    assert client.post("/api/runs", json={"name": "Bad Name", "robot": "crab-mini"}).status_code == 422
