"""CPU imitation baseline and optional remote openpi policy."""
import numpy as np
from .core import PROMPT
from .visual_data import CAMERA_LAYOUT, policy_observation

def load_residual(path):
    """Load an evaluation policy across NumPy 1/2 without unpickling stale rollout arrays."""
    import json
    import zipfile
    from pathlib import Path
    from gymnasium import spaces
    from stable_baselines3 import SAC
    path=Path(path)
    if path.suffix!=".zip": path=path.with_suffix(".zip")
    with zipfile.ZipFile(path) as archive:
        data=json.loads(archive.read("data"))
    for key,shape in (("observation_space",[9]),("action_space",[2])):
        if data.get(key,{}).get("_shape")!=shape:
            raise ValueError(f"{path}: incompatible {key}; expected {shape}")
    return SAC.load(path,device="cpu",custom_objects={
        "observation_space":spaces.Box(-np.inf,np.inf,(9,),dtype=np.float32),
        "action_space":spaces.Box(-1.,1.,(2,),dtype=np.float32),
        "_last_obs":None,"_last_original_obs":None,"_last_episode_starts":None,
        "lr_schedule":lambda _:3e-4,
    })

class RidgePolicy:
    def __init__(self, x, weight, offset, coefficients):
        self.x,self.weight,self.offset,self.coefficients=x,weight,offset,coefficients

    def features(self,x):
        normalized=(x-self.x[0])/self.x[1]
        return np.column_stack((np.ones(len(x)),normalized,np.cos(normalized@self.weight+self.offset)))

    @classmethod
    def fit(cls,x,y):
        rng=np.random.default_rng(1234)
        stats=np.stack((x.mean(0),x.std(0).clip(.08)))
        model=cls(stats,rng.normal(0,.48,(x.shape[1],160)),rng.uniform(0,2*np.pi,160),None)
        f=model.features(x)
        model.coefficients=np.linalg.solve(f.T@f+.35*np.eye(f.shape[1]),f.T@y)
        return model

    def __call__(self,env):
        return np.clip((self.features(env.obs()[None])@self.coefficients)[0],-1,1).astype(np.float32)

    def save(self,path):
        np.savez(path,x=self.x,weight=self.weight,offset=self.offset,coef=self.coefficients)

    @classmethod
    def load(cls,path):
        with np.load(path) as f: return cls(f["x"],f["weight"],f["offset"],f["coef"])

class RemotePi:
    def __init__(self,host,port):
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        self.policy=WebsocketClientPolicy(host=host,port=port,inference_timeout=600.)
        self.metadata=self.policy.get_server_metadata()
    def close(self):
        self.policy.close()
    def __call__(self,env):
        return self.predict_chunk(env)[0].copy()

    def predict_chunk(self,env):
        images = env.images()
        if getattr(self, "metadata", {}).get("camera_layout") == CAMERA_LAYOUT:
            obs = policy_observation(env.obs(), images, PROMPT)
        else:
            # Historical servers use just the original slots.
            front, rear = images[:2]
            obs = {"observation/image": front, "observation/wrist_image": rear,
                   "observation/state": env.obs(), "prompt": PROMPT}
        a=np.asarray(self.policy.infer(obs)["actions"])
        if a.ndim!=2 or not len(a) or a.shape[1]!=2 or not np.isfinite(a).all():
            raise ValueError("invalid action chunk from openpi")
        return np.clip(a,-1,1).astype(np.float32)
