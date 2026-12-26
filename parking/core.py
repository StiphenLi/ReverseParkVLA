"""Parking geometry, inverse exit manoeuvre and rear-axle bicycle simulation (SI)."""
from dataclasses import dataclass
import math
import numpy as np

DT=.1
L=2.65
MAX_STEER=.58
MAX_SPEED=1.35
GOAL=np.array([0.,-3.05,math.pi/2])
PROMPT="Reverse into the marked central bay and stop."
BAY=np.array([[-1.48,-4.45],[1.48,-4.45],[1.48,.98],[-1.48,.98]])
NEIGHBOURS=(-3.,3.)

def validate_action(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("expected two finite controls: steering, signed speed")
    return np.clip(action, -1, 1)

def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi

def rectangle(center,heading,length,width):
    c,s=np.cos(heading),np.sin(heading)
    corners=np.array([[1,1],[1,-1],[-1,-1],[-1,1]])*[length/2,width/2]
    return corners@np.array([[c,s],[-s,c]])+center

def overlap(a,b):
    for poly in (a,b):
        for edge in (poly[1]-poly[0],poly[2]-poly[1]):
            axis=np.array([-edge[1],edge[0]])
            pa,pb=a@axis,b@axis
            if max(pa)<min(pb) or max(pb)<min(pa):
                return False
    return True

def footprint(q):
    center=q[:2]+1.17*np.array([np.cos(q[2]),np.sin(q[2])])
    return rectangle(center,q[2],4.38,1.82)

def obstacles():
    return [rectangle([x,-1.88],np.pi/2,4.38,1.82) for x in NEIGHBOURS]

def advance(q,dist,steer):
    theta=q[2]
    dh=dist*np.tan(steer)/L
    half=theta+dh/2
    chord=dist*np.sinc(dh/(2*np.pi))
    return np.array([q[0]+chord*np.cos(half),q[1]+chord*np.sin(half),wrap(theta+dh)])

def reference(side):
    path=[GOAL.copy()]
    for s in np.arange(0,11.3,.1):
        # Begin bending only after clearing the neighbouring vehicles.
        wheel= -side*np.arctan(L/5.0) if 2.9<=s<10.75 else 0.
        path.append(advance(path[-1],.1,wheel))
    return np.asarray(path)

@dataclass
class State:
    q: np.ndarray
    speed: float=0.
    steer: float=0.
    settled: int=0
    step: int=0
    contact: bool=False

class Parking:
    def reset(self,seed):
        rng=np.random.default_rng(seed)
        self.side=int(rng.choice([-1,1]))
        self.path=reference(self.side)
        q=self.path[-1].copy()
        q[:2]+=rng.uniform(-.18,.18,2)
        q[2]+=rng.uniform(-.045,.045)
        self.state=State(q)
        return self.obs()

    def obs(self):
        st=self.state
        x,y,yaw=st.q
        c,s=np.cos(yaw),np.sin(yaw)
        dx,dy=GOAL[:2]-st.q[:2]
        delta=wrap(GOAL[2]-yaw)
        return np.array([(dx*c+dy*s)/12,(-dx*s+dy*c)/12,np.sin(delta),np.cos(delta),
                         st.speed/MAX_SPEED,st.steer/MAX_STEER,self.side],np.float32)

    def expert(self):
        st=self.state
        ds=np.linalg.norm(self.path[:,:2]-st.q[:2],axis=1)
        ix=int(ds.argmin())
        target=self.path[max(ix-12,0),:2]-st.q[:2]
        lateral=-np.sin(st.q[2])*target[0]+np.cos(st.q[2])*target[1]
        steer=np.arctan2(2*L*lateral,max(np.dot(target,target),.15))
        remaining=ix*.1
        vel=-min(1.08,.95*remaining)
        if remaining<.15: vel=0.
        return np.clip([steer/MAX_STEER,vel/MAX_SPEED],-1,1).astype(np.float32)

    def step(self,normalized):
        st=self.state
        u=validate_action(normalized)
        target=u[1]*MAX_SPEED
        speed=st.speed+np.clip(target-st.speed,-.9*DT,.9*DT)
        steer=st.steer+np.clip(u[0]*MAX_STEER-st.steer,-1.2*DT,1.2*DT)
        st.q=advance(st.q,.5*(speed+st.speed)*DT,steer)
        st.speed,st.steer=speed,steer
        return self.score()

    def score(self,extra_contact=False,body=None):
        st=self.state
        st.step+=1
        poly=footprint(st.q) if body is None else body
        # CARLA supplies its measured body and checks actual actor bounding boxes.
        # Its Tesla dimensions need not match the synthetic bicycle obstacles.
        cpu_contact=body is None and any(overlap(poly,o) for o in obstacles())
        st.contact=bool(st.contact or extra_contact or cpu_contact)
        inside=bool(np.all(poly>=BAY.min(0)) and np.all(poly<=BAY.max(0)))
        heading=abs(wrap(st.q[2]-GOAL[2]))
        st.settled=st.settled+1 if inside and heading<=np.deg2rad(8) and abs(st.speed)<.055 else 0
        success=st.settled>=6 and not st.contact
        terminal=success or st.contact
        timeout=st.step>=230 and not terminal
        distance=float(np.linalg.norm(st.q[:2]-GOAL[:2]))
        desired_center=GOAL[:2]+np.array([0,1.17])
        center_error=float(np.linalg.norm(poly.mean(0)-desired_center))
        return self.obs(),dict(success=success,collision=st.contact,timeout=timeout,
            terminal=terminal,distance_m=distance,center_error_m=center_error,
            heading_deg=float(np.rad2deg(heading)),steps=st.step,
            inside_bay=inside, settled_steps=st.settled)
