"""Regressions for reproduction failures; no optimizer updates or CARLA server."""
import json
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from parking.core import Parking
from parking.data_check import audit_collections
from parking.policies import RidgePolicy, load_residual
from pi05_pipeline import import_runtime_script


def camera_fixture(path, side=1):
    image=np.zeros((2,224,224,3),np.uint8)
    state=np.zeros((2,7),np.float32)
    state[:,6]=side
    np.savez_compressed(path,state=state,actions=np.zeros((2,2),np.float32),front=image,rear=image,
                        frame=np.array([10,11]),timestamp=np.array([1.,1.1]))


class WorkflowTests(unittest.TestCase):
    def test_websocket_roundtrip_preserves_camera_and_action_channels(self):
        from websockets.sync.server import serve
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        from openpi_client import msgpack_numpy
        packer=msgpack_numpy.Packer()
        def handler(ws):
            ws.send(packer.pack({"task":"parking-test"}))
            obs=msgpack_numpy.unpackb(ws.recv())
            ws.send(packer.pack({"actions":obs["actions"]}))
        with serve(handler,"127.0.0.1",0) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            client=WebsocketClientPolicy("127.0.0.1",server.socket.getsockname()[1],connection_timeout=3)
            try:
                actions=np.array([[.2,-.4]],np.float32)
                np.testing.assert_array_equal(client.infer({"actions":actions})["actions"],actions)
                self.assertEqual(client.get_server_metadata()["task"],"parking-test")
            finally:
                client.close();server.shutdown();thread.join(timeout=5)

    def test_policy_connection_timeout_is_bounded(self):
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        with patch("websockets.sync.client.connect",side_effect=ConnectionRefusedError), \
                patch("openpi_client.websocket_client_policy.time.sleep"):
            with self.assertRaises(TimeoutError):
                WebsocketClientPolicy("127.0.0.1",8000,connection_timeout=.01)

    def test_residual_loads_on_cpu(self):
        from stable_baselines3 import SAC
        from parking.experiment import make_rl
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "residual.zip"
            env = make_rl(Parking(), lambda _: np.zeros(2, np.float32))
            SAC("MlpPolicy", env, device="cpu", seed=0).save(path)
            model = load_residual(path)
        action,_=model.predict(np.zeros(9,np.float32),deterministic=True)
        self.assertEqual(action.shape,(2,))
        self.assertTrue(np.isfinite(action).all())

    def test_nonfinite_controls_rejected_before_physics(self):
        env=Parking(); env.reset(0)
        before=env.state.q.copy()
        for action in ([0,np.nan],[np.inf,0],[0],[[0,0]]):
            with self.assertRaises(ValueError): env.step(action)
        np.testing.assert_array_equal(env.state.q,before)

    def test_heldout_seed_collision_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folders={key:Path(d)/key for key in ("train","validation")}
            for folder in folders.values():
                folder.mkdir(); camera_fixture(folder/"episode_1.npz")
            with self.assertRaisesRegex(ValueError,"seed 1 reused"):
                audit_collections(folders)

    def test_valid_splits_preserve_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            folders={key:Path(d)/key for key in ("train","validation")}
            for index,folder in enumerate(folders.values()):
                folder.mkdir(); camera_fixture(folder/f"episode_{index}.npz",1 if index else -1)
            report=audit_collections(folders)
            self.assertEqual(report["train"]["total_frames"],2)
            self.assertEqual(len(report["train"]["episodes"][0]["sha256"]),64)

    def test_spawn_can_import_runtime_transform(self):
        with tempfile.TemporaryDirectory() as d:
            scripts=Path(d)/"scripts"; scripts.mkdir()
            name="parking_spawn_fixture"
            (scripts/f"{name}.py").write_text("class Transform: pass\n",encoding="utf8")
            try:
                module=import_runtime_script(Path(d),name)
                payload=pickle.dumps(module.Transform())
                # Spawned Python has to find a real module, unlike runpy's temporary name.
                code="import sys,pickle;sys.path.insert(0,sys.argv[1]);print(type(pickle.loads(sys.stdin.buffer.read())).__name__)"
                result=subprocess.run([sys.executable,"-c",code,str(scripts)],input=payload,capture_output=True,check=True)
                self.assertEqual(result.stdout.strip(),b"Transform")
            finally:
                sys.modules.pop(name,None)
                sys.path.remove(str(scripts.resolve()))

    def test_rl_training_seeds_exclude_documented_validation(self):
        from parking.experiment import make_rl
        seeds=[]
        core=SimpleNamespace(state=SimpleNamespace(q=np.zeros(3)),path=np.zeros((1,3)),
                             obs=lambda:np.zeros(7),reset=lambda seed:seeds.append(seed))
        env=make_rl(core,lambda _:np.zeros(2))
        for seed in range(30): env.reset(seed=seed)
        self.assertTrue(all(0<=seed<100000 for seed in seeds))

    def test_model_directory_independent_of_output(self):
        from parking.experiment import nominal
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(policy="ridge",out=Path("missing-results"),model_dir=Path(d))
            RidgePolicy.fit(np.zeros((2,7)),np.zeros((2,2))).save(args.model_dir/"imitation.npz")
            model=nominal(args)
        env=Parking();env.reset(0)
        self.assertEqual(model(env).shape,(2,))

    def test_cli_evaluation_defaults_to_heldout(self):
        from parking.experiment import main
        with tempfile.TemporaryDirectory() as d, patch.object(sys,"argv",["experiment","evaluate","--policy","expert","--out",d]), \
                patch("parking.experiment.make_backend",return_value=Parking()), patch("parking.experiment.evaluate") as evaluate:
            main()
            self.assertEqual(evaluate.call_args.args[0].seed,2000000)

    def test_invalid_cli_does_not_touch_carla(self):
        from parking.experiment import main
        with patch.object(sys,"argv",["experiment","evaluate","--backend","carla","--save-images"]), \
                patch("parking.experiment.make_backend") as backend:
            with self.assertRaises(SystemExit): main()
            backend.assert_not_called()

    def test_report_counts_paired_outcomes(self):
        from parking.report import build_report
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"evaluation.csv").write_text(
                "policy,seed,success,collision,timeout,center_error_m,heading_deg,steps\n"
                "nominal,3,True,False,False,0.2,1.0,160\n"
                "residual,3,False,False,True,0.8,3.0,230\n"
                "nominal,4,True,False,False,0.1,2.0,165\n"
                "residual,4,True,False,False,0.1,1.0,166\n", encoding="utf8")
            html=build_report(Path(d),Path(d))
            result=json.loads((Path(d)/"summary.json").read_text())
            self.assertEqual(result["policies"]["nominal"]["success"],2)
            self.assertEqual(result["paired"]["nominal_only"],1)
            self.assertEqual(result["paired"]["both_success"],1)
            self.assertIn("data:image/png;base64,",html.read_text(encoding="utf8"))


if __name__=="__main__":
    unittest.main()
