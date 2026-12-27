"""Dedicated CARLA session with a generated flat proving ground and four cameras."""
import math
from queue import Empty,Queue
import numpy as np
from .core import BAY, GOAL, Parking, DT, MAX_SPEED, MAX_STEER, NEIGHBOURS, rectangle, validate_action, overlap, wrap
from .safety import safe_target_speed
from .precision import MAX_APPROACH_SPEED, final_command
from .scenarios import TESLA, challenge

ROAD="""<OpenDRIVE><header revMajor="1" revMinor="4" name="parking" version="1.0" date="" north="0" south="0" east="0" west="0"/>
<road name="test" length="120" id="1" junction="-1"><link/><planView>
<geometry s="0" x="0" y="0" hdg="0" length="120"><line/></geometry></planView>
<elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
<lanes><laneSection s="0"><left><lane id="1" type="driving" level="false"><link/>
<width sOffset="0" a="18" b="0" c="0" d="0"/></lane></left>
<center><lane id="0" type="none" level="false"><link/></lane></center>
<right><lane id="-1" type="driving" level="false"><link/><width sOffset="0" a="18" b="0" c="0" d="0"/></lane></right>
</laneSection></lanes></road></OpenDRIVE>"""

class CarlaParking(Parking):
    def __init__(self,host,port):
        import carla
        self.c=carla
        client=carla.Client(host,port)
        self.prevent_collisions = True
        self.precise_stop = False
        self.challenge = False
        self.original_weather = None
        self.client=client  # Keep sensor streams alive for the full session.
        client.set_timeout(30.)
        if not client.get_server_version().startswith("0.9.15"):
            raise RuntimeError("this backend requires a dedicated CARLA 0.9.15 server")
        self.world=client.generate_opendrive_world(ROAD)
        self.old_settings=self.world.get_settings()
        settings=self.world.get_settings()
        settings.synchronous_mode=True
        settings.no_rendering_mode=False
        settings.fixed_delta_seconds=DT
        settings.substepping=True
        settings.max_substeps=10
        settings.max_substep_delta_time=.01
        self.world.apply_settings(settings)
        self.actors=[]
        self.sensors=[]
        self.queues=[]
        self.contacts=Queue()

    def transform(self,q,z=.55):
        return self.c.Transform(self.c.Location(x=60+float(q[0]),y=-float(q[1]),z=z),
                                self.c.Rotation(yaw=-math.degrees(q[2])))

    def clear(self):
        for actor in self.sensors:
            if actor.is_alive: actor.stop()
        for actor in reversed(self.actors):
            if actor.is_alive: actor.destroy()
        self.actors=[]; self.sensors=[]; self.queues=[]
        self.contacts=Queue()

    def spawn(self,bp,transform,parent=None):
        actor=self.world.spawn_actor(bp,transform,attach_to=parent)
        self.actors.append(actor)
        return actor

    def reset(self,seed):
        self.clear()
        super().reset(seed)
        self.replan = False
        self.finishing = False
        self.hold_brake = False
        self.speed_pause = False
        self.profile = "standard"
        neighbours = [(TESLA, (x, -1.88, np.pi/2)) for x in NEIGHBOURS]
        if self.challenge:
            from .core import reference
            scenario = challenge(seed)
            self.profile = scenario.name
            self.side, self.state.q = scenario.side, scenario.start
            self.path = reference(self.side)
            neighbours = scenario.parked
            if self.original_weather is None:
                self.original_weather = self.world.get_weather()
            self.world.set_weather(getattr(self.c.WeatherParameters, scenario.weather))
        lib=self.world.get_blueprint_library()
        bp=lib.find(TESLA)
        self.parked=[]
        for vehicle, pose in neighbours:
            car=self.spawn(lib.find(vehicle), self.transform(pose))
            self.parked.append(car)
            car.set_simulate_physics(False)
        q=self.state.q.copy()
        q[:2]+=1.17*np.array([np.cos(q[2]),np.sin(q[2])])
        self.ego=self.spawn(bp,self.transform(q))
        wheels=self.ego.get_physics_control().wheels
        self.wheel_limit=math.radians(max(w.max_steer_angle for w in wheels))
        camera_bp=lib.find("sensor.camera.rgb")
        for k,v in (("image_size_x","224"),("image_size_y","224"),("fov","100")):
            camera_bp.set_attribute(k,v)
        # Order matches visual_data.CAMERAS. CARLA +y points right.
        for x,y,yaw in ((1.45,0.,0.),(-1.65,0.,180.),(0.,-1.,-90.),(0.,1.,90.)):
            mount=self.c.Transform(self.c.Location(x=x,y=y,z=1.48),self.c.Rotation(pitch=-13,yaw=yaw))
            sensor=self.spawn(camera_bp,mount,self.ego)
            queue=Queue()
            sensor.listen(queue.put)
            self.queues.append(queue); self.sensors.append(sensor)
        collision=self.spawn(lib.find("sensor.other.collision"),self.c.Transform(),self.ego)
        collision.listen(self.contacts.put)
        self.sensors.append(collision)
        self.reverse=False
        self.ego.apply_control(self.c.VehicleControl(brake=1.))
        # Mark the target bay on the ground in the RGB viewport.
        for a,b in zip(BAY,np.roll(BAY,-1,axis=0)):
            def point(x): return self.c.Location(x=60+float(x[0]),y=-float(x[1]),z=.035)
            self.world.debug.draw_line(point(a),point(b),thickness=.06,color=self.c.Color(255,255,255),life_time=30.)
        for _ in range(11):
            self.world.tick()
        self.tick()
        self.read_pose()
        return self.obs()

    def tick(self):
        frame=self.world.tick()
        self.rgb=[]
        timestamps=[]
        for queue in self.queues:
            while True:
                try:
                    image=queue.get(timeout=12)
                except Empty as exc:
                    raise RuntimeError(f"camera timed out at frame {frame}; keep RGB rendering enabled") from exc
                if image.frame>=frame: break
            if image.frame!=frame: raise RuntimeError("camera frame mismatch")
            timestamps.append(image.timestamp)
            bgra=np.frombuffer(image.raw_data,dtype=np.uint8).reshape(image.height,image.width,4)
            self.rgb.append(bgra[:,:,:3][:,:,::-1].copy())
        if not np.allclose(timestamps, timestamps[0], rtol=0, atol=1e-6):
            raise RuntimeError("camera timestamp mismatch")
        self.frame=frame
        self.timestamp=float(timestamps[0])

    def images(self): return tuple(self.rgb)

    def read_pose(self):
        tf=self.ego.get_transform()
        yaw=-math.radians(tf.rotation.yaw)
        vec=np.array([np.cos(yaw),np.sin(yaw)])
        pos=np.array([tf.location.x-60,-tf.location.y])-1.17*vec
        v=self.ego.get_velocity()
        self.state.q=np.array([*pos,yaw])
        self.state.speed=float(np.dot(vec,[v.x,-v.y]))

    @staticmethod
    def actor_rectangle(actor):
        transform = actor.get_transform()
        box = actor.bounding_box
        center = transform.transform(box.location)
        heading = -math.radians(transform.rotation.yaw + box.rotation.yaw)
        return rectangle([center.x - 60, -center.y], heading, 2 * box.extent.x, 2 * box.extent.y)

    def step(self,action):
        cmd = validate_action(action)
        body = self.actor_rectangle(self.ego)
        obstacles = [self.actor_rectangle(car) for car in self.parked]
        q = self.state.q
        inside = np.all(body >= BAY.min(0)) and np.all(body <= BAY.max(0))
        parking_stop = (
            inside and np.linalg.norm(q[:2] - GOAL[:2]) <= .35
            and abs(wrap(q[2] - GOAL[2])) <= math.radians(5)
        )
        if self.precise_stop and (inside or self.finishing):
            # Take over early only if the entire body is inside and the remaining
            # path is aligned and clear. Otherwise retain the original stop rule.
            finish = final_command(q, body, self.state.speed)
            if self.finishing or parking_stop or finish[1] < 0:
                self.finishing = True
                self.speed_pause = (self.state.speed < -MAX_APPROACH_SPEED or
                                    (self.speed_pause and abs(self.state.speed) > .035))
                cmd = np.zeros(2, np.float32) if self.hold_brake or self.speed_pause else finish
                parking_stop = bool(cmd[1] == 0)
                # A transient speed excursion commands an immediate brake. Recheck
                # the entire corridor once stationary, never bypass the collision guard.
                self.hold_brake = self.hold_brake or (parking_stop and not self.speed_pause)
        requested_speed = float(cmd[1] * MAX_SPEED)
        safe_speed = requested_speed
        if self.prevent_collisions and not parking_stop:
            safe_speed = safe_target_speed(
                q, body, obstacles, self.state.speed, self.state.steer,
                requested_speed, float(cmd[0] * MAX_STEER),
            )
        blocked = safe_speed == 0 and abs(requested_speed) >= .035
        slowdown = 0 < abs(safe_speed) < abs(requested_speed)
        self.replan = blocked or slowdown
        if parking_stop:
            safe_speed = 0.0
        if blocked or parking_stop:
            cmd = np.array([np.clip(self.state.steer / MAX_STEER, -1, 1), 0], dtype=np.float32)
        elif slowdown:
            cmd[1] = safe_speed / MAX_SPEED
        self.applied_command = cmd
        desired = safe_speed
        if abs(self.state.speed)<.08 and abs(desired)>.035:
            self.reverse=desired<0
        switching=(desired<-.035 and not self.reverse) or (desired>.035 and self.reverse)
        err=abs(desired)-abs(self.state.speed)
        throttle=0. if switching or abs(desired)<.035 else float(np.clip(.8*err,0,1))
        brake=1. if switching or abs(desired)<.035 else float(np.clip(-.65*err,0,1))
        # Model 3 reverse rollouts measured 0.185/m at a requested 0.247/m.
        # Compensate for the low-speed steering response before actuator clipping.
        steering_gain=1.33
        steer=float(np.clip(-cmd[0]*MAX_STEER*steering_gain/max(self.wheel_limit,1e-3),-1,1))
        self.ego.apply_control(self.c.VehicleControl(throttle=throttle,brake=brake,steer=steer,reverse=self.reverse))
        self.tick()
        self.read_pose()
        self.state.steer=-steer*self.wheel_limit/steering_gain
        body = self.actor_rectangle(self.ego)
        hit=False
        while True:
            try: ev=self.contacts.get_nowait()
            except Empty: break
            if ev.other_actor.type_id.startswith(("vehicle.","walker.","static.")) and "road" not in ev.other_actor.type_id:
                hit=True
        hit |= any(overlap(body, obstacle) for obstacle in obstacles)
        obs, outcome = self.score(hit, body)
        outcome.update(safety_brake=bool(blocked), safety_slowdown=bool(slowdown),
                       parking_stop=bool(parking_stop))
        return obs, outcome

    def close(self):
        self.clear()
        if self.original_weather is not None:
            self.world.set_weather(self.original_weather)
        self.world.apply_settings(self.old_settings)
