"""CPU imitation baseline and optional remote openpi policy."""
import numpy as np
from .core import PROMPT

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
        self.policy=WebsocketClientPolicy(host=host,port=port)
    def __call__(self,env):
        front,rear=env.images()
        obs={"observation/image":front,"observation/wrist_image":rear,
             "observation/state":env.obs(),"prompt":PROMPT}
        a=np.asarray(self.policy.infer(obs)["actions"])
        if a.ndim!=2 or not len(a) or a.shape[1]!=2 or not np.isfinite(a).all():
            raise ValueError("invalid action chunk from openpi")
        return np.clip(a[0,:2],-1,1).astype(np.float32)
