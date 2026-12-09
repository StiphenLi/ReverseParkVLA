"""Check the CPU/client environment and optionally connect to CARLA without changing its world."""
import argparse
import importlib
import importlib.metadata
import json
import platform
import sys
from .artifacts import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--carla",action="store_true")
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=2000)
    p.add_argument("--out")
    args=p.parse_args()
    report={"python":platform.python_version(),"packages":{},"errors":[]}
    if sys.version_info[:2] not in ((3,10),(3,11),(3,12)):
        report["errors"].append("use Python 3.10 (CARLA) or Python 3.11/3.12 (CPU)")
    packages={"numpy":"numpy","torch":"torch","gymnasium":"gymnasium",
              "stable-baselines3":"stable_baselines3","matplotlib":"matplotlib"}
    if args.carla:
        packages.update({"carla":"carla","openpi-client":"openpi_client.websocket_client_policy"})
        if sys.version_info[:2]!=(3,10): report["errors"].append("CARLA 0.9.15 requires the Python 3.10 client environment")
    for distribution,module in packages.items():
        try:
            importlib.import_module(module)
            report["packages"][distribution]=importlib.metadata.version(distribution)
        except Exception as exc:
            report["errors"].append(f"{distribution}: {exc}")
    if args.carla and "carla" in report["packages"]:
        try:
            import carla
            client=carla.Client(args.host,args.port)
            client.set_timeout(5.)
            report["carla_server"]=client.get_server_version()
            if not report["carla_server"].startswith("0.9.15"):
                report["errors"].append("server must be CARLA 0.9.15")
        except Exception as exc:
            report["errors"].append(f"CARLA connection failed: {exc}")
    if args.out: write_json(args.out,report)
    print(json.dumps(report,indent=2))
    return 1 if report["errors"] else 0


if __name__=="__main__":
    raise SystemExit(main())
