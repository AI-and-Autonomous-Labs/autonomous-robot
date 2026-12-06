"""A tiny stand-in for the `carla` module, for integration tests without the simulator.

World: a straight two-lane road along +x (left-handed, like CARLA: y = right).
    ego lane  : lane_id -2, centre y = 0
    left lane : lane_id -1, centre y = -3.5   (same direction)
Painted lines at y = +1.75 (solid), -1.75 (dashed) and -5.25 (solid).
The car is a kinematic bicycle; the camera image is ray-cast from the car
pose and the LiDAR returns road points plus the front faces of obstacles.
Optional traffic lights have a stop line across the ego lane at a given x and
a fixed timetable of states. Only the API used by lanebot/sim is implemented.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synthetic import RoadRenderer  # noqa: E402

LANE_W = 3.5
ROAD_LEN = 3000.0
EXTENTS = {"vehicle.tesla.model3": (2.4, 0.95, 0.75), "vehicle.audi.a2": (1.85, 0.9, 0.78), "vehicle.mini.cooper": (1.9, 0.9, 0.75),
           "static.prop.trafficcone01": (0.2, 0.2, 0.35), "static.prop.streetbarrier": (0.6, 0.2, 0.5),
           "walker.pedestrian.0001": (0.25, 0.25, 0.9)}


# --------------------------------------------------------------- basic types
class Vector3D:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def __add__(self, o):
        return type(self)(self.x + o.x, self.y + o.y, self.z + o.z)


class Location(Vector3D):
    def distance(self, o):
        return math.dist((self.x, self.y, self.z), (o.x, o.y, o.z))


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = float(pitch), float(yaw), float(roll)


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()

    def get_forward_vector(self):
        y = math.radians(self.rotation.yaw)
        return Vector3D(math.cos(y), math.sin(y), 0)

    def get_right_vector(self):
        y = math.radians(self.rotation.yaw)
        return Vector3D(-math.sin(y), math.cos(y), 0)


class Color:
    def __init__(self, r=0, g=0, b=0, a=255):
        pass


class VehicleControl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0, hand_brake=False, reverse=False):
        self.throttle, self.steer, self.brake, self.hand_brake = throttle, steer, brake, hand_brake


class LaneType:
    Driving = "Driving"
    Sidewalk = "Sidewalk"


class TrafficLightState:
    Red = "Red"
    Yellow = "Yellow"
    Green = "Green"
    Off = "Off"
    Unknown = "Unknown"


class WeatherParameters:
    ClearNoon = "ClearNoon"
    WetCloudyNoon = "WetCloudyNoon"


command = types.SimpleNamespace(DestroyActor=lambda actor: ("destroy", actor))


class BoundingBox:
    def __init__(self, ext):
        self.extent = Vector3D(*ext)
        self.location = Vector3D(0, 0, ext[2])


# -------------------------------------------------------------------- map
class Waypoint:
    def __init__(self, x, lane_id=-2):
        self.x = float(x)
        self.lane_id = lane_id
        self.road_id = 1
        self.lane_width = LANE_W
        self.lane_type = LaneType.Driving
        self.is_junction = False
        y = 0.0 if lane_id == -2 else -LANE_W
        self.transform = Transform(Location(self.x, y, 0.0), Rotation(yaw=0.0))

    def next(self, d):
        return [Waypoint(self.x + d, self.lane_id)] if self.x + d < ROAD_LEN else []

    def previous(self, d):
        return [Waypoint(self.x - d, self.lane_id)] if self.x - d > -50 else []

    def get_left_lane(self):
        return Waypoint(self.x, -1) if self.lane_id == -2 else None

    def get_right_lane(self):
        return Waypoint(self.x, -2) if self.lane_id == -1 else None


class Map:
    name = "Carla/Maps/Town04"

    def __init__(self, spawn_y=0.0, spawn_yaw=0.0):
        self._spawn = [Transform(Location(0.0, spawn_y, 0.0), Rotation(yaw=spawn_yaw))]

    def get_spawn_points(self):
        return [Transform(Location(t.location.x, t.location.y, t.location.z), Rotation(yaw=t.rotation.yaw))
                for t in self._spawn]

    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        return Waypoint(location.x, -1 if location.y < -LANE_W / 2 else -2)


# ------------------------------------------------------------------ actors
class Blueprint:
    def __init__(self, id):
        self.id = id
        self.attrs = {}

    def has_attribute(self, k):
        return True

    def set_attribute(self, k, v):
        self.attrs[k] = v


class BlueprintLibrary:
    def find(self, id):
        return Blueprint(id)


class Actor:
    _next_id = 1

    def __init__(self, world, bp, tf, parent=None):
        self.world, self.type_id, self.parent = world, bp.id, parent
        self.attrs = dict(bp.attrs)
        self.id = Actor._next_id
        Actor._next_id += 1
        self.tf = Transform(Location(tf.location.x, tf.location.y, tf.location.z),
                            Rotation(tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll))
        self.bounding_box = BoundingBox(EXTENTS.get(bp.id, (0.5, 0.5, 0.5)))
        self.callback = None
        self.is_listening = False
        self.alive = True

    def get_transform(self):
        return self.tf

    def get_location(self):
        return self.tf.location

    def set_transform(self, tf):
        self.tf = Transform(Location(tf.location.x, tf.location.y, tf.location.z),
                            Rotation(tf.rotation.pitch, tf.rotation.yaw, tf.rotation.roll))

    def set_simulate_physics(self, on):
        pass

    def listen(self, cb):
        self.callback, self.is_listening = cb, True

    def stop(self):
        self.is_listening = False

    def destroy(self):
        self.alive = False
        if self in self.world.actors:
            self.world.actors.remove(self)


class Vehicle(Actor):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.v = 0.0
        self.control = VehicleControl()
        self.steer_state = 0.0

    def apply_control(self, c):
        self.control = c

    def get_velocity(self):
        y = math.radians(self.tf.rotation.yaw)
        return Vector3D(self.v * math.cos(y), self.v * math.sin(y), 0)

    def get_physics_control(self):
        return types.SimpleNamespace(wheels=[types.SimpleNamespace(max_steer_angle=70.0)])

    def set_simulate_physics(self, on):
        pass

    def step(self, dt):
        c = self.control
        if self.parent is not None or not self.world.is_ego(self):
            return
        acc = 4.0 * c.throttle - 9.0 * max(c.brake, 1.0 if c.hand_brake else 0.0) - 0.02 * self.v * self.v
        self.v = max(0.0, self.v + acc * dt)
        self.steer_state += max(-0.15, min(0.15, c.steer - self.steer_state))   # steering lag
        delta = self.steer_state * math.radians(70.0)
        yaw = math.radians(self.tf.rotation.yaw)
        yaw += self.v / 2.9 * math.tan(delta) * dt
        self.tf.rotation.yaw = math.degrees(yaw)
        self.tf.location.x += self.v * math.cos(yaw) * dt
        self.tf.location.y += self.v * math.sin(yaw) * dt


class Sensor(Actor):
    pass


class TrafficLight:
    """Stop line across the ego lane at x = stop_x; state from `schedule` [(t_from, state), ...]."""
    _next_id = 1000

    def __init__(self, world, stop_x, schedule):
        self.world, self.stop_x, self.schedule = world, float(stop_x), list(schedule)
        self.id = TrafficLight._next_id
        TrafficLight._next_id += 1
        self.type_id = "traffic.traffic_light"
        self.frozen_state = None

    def get_stop_waypoints(self):
        return [Waypoint(self.stop_x, -2)]

    def get_state(self):
        if self.frozen_state is not None:
            return self.frozen_state
        st = self.schedule[0][1]
        for t, state in self.schedule:
            if self.world.elapsed >= t:
                st = state
        return st

    def set_state(self, state):
        self.frozen_state = state

    def freeze(self, on):
        if not on:
            self.frozen_state = None


class ActorList(list):
    def filter(self, pattern):
        prefix = pattern.rstrip("*")
        return ActorList(a for a in self if getattr(a, "type_id", "").startswith(prefix))


# ------------------------------------------------------------------- world
class Settings:
    def __init__(self):
        self.synchronous_mode = False
        self.fixed_delta_seconds = None
        self.no_rendering_mode = False


class World:
    def __init__(self, map_):
        self.map = map_
        self.settings = Settings()
        self.actors = []
        self.frame = 0
        self.elapsed = 0.0
        self.debug = types.SimpleNamespace(draw_string=lambda *a, **k: None, draw_point=lambda *a, **k: None)
        self._renderers = {}
        self._ego = None
        self._lane_side = {}
        self.collisions = 0
        self.traffic_lights = [TrafficLight(self, x, sched) for x, sched in Client.lights]

    def get_actors(self, ids=None):
        return ActorList(self.actors + self.traffic_lights)

    def get_map(self):
        return self.map

    def get_settings(self):
        s = Settings()
        s.__dict__.update(self.settings.__dict__)
        return s

    def apply_settings(self, s):
        self.settings = s

    def set_weather(self, w):
        pass

    def get_blueprint_library(self):
        return BlueprintLibrary()

    def get_spectator(self):
        return types.SimpleNamespace(set_transform=lambda tf: None)

    def get_snapshot(self):
        return types.SimpleNamespace(timestamp=types.SimpleNamespace(elapsed_seconds=self.elapsed), frame=self.frame)

    def is_ego(self, actor):
        return actor is self._ego

    def try_spawn_actor(self, bp, tf, attach_to=None):
        if bp.id.startswith("vehicle."):
            for a in self.actors:          # refuse overlapping spawns like CARLA
                if isinstance(a, Vehicle) and a.parent is None and a.get_location().distance(tf.location) < 3.0:
                    return None
            actor = Vehicle(self, bp, tf, attach_to)
            if self._ego is None:
                self._ego = actor
        elif bp.id.startswith("sensor."):
            actor = Sensor(self, bp, tf, attach_to)
        else:
            actor = Actor(self, bp, tf, attach_to)
        self.actors.append(actor)
        return actor

    def spawn_actor(self, bp, tf, attach_to=None):
        a = self.try_spawn_actor(bp, tf, attach_to)
        if a is None:
            raise RuntimeError("spawn failed")
        return a

    def obstacles(self):
        return [a for a in self.actors if a.parent is None and a is not self._ego and not isinstance(a, Sensor)]

    def tick(self):
        dt = self.settings.fixed_delta_seconds or 0.05
        for a in list(self.actors):
            if isinstance(a, Vehicle):
                a.step(dt)
        self.frame += 1
        self.elapsed += dt
        self._check_events()
        for s in list(self.actors):
            if isinstance(s, Sensor) and s.is_listening and s.callback:
                data = self._sensor_data(s)
                if data is not None:
                    s.callback(data)
        return self.frame

    # ------------------------------------------------------------ sensors
    def _check_events(self):
        ego = self._ego
        if ego is None:
            return
        ex, ey = ego.tf.location.x, ego.tf.location.y
        for ob in self.obstacles():
            o = ob.get_location()
            e = ob.bounding_box.extent
            if abs(o.x - ex) < e.x + 2.4 and abs(o.y - ey) < e.y + 0.95:
                if not getattr(ob, "_hit", False):
                    ob._hit = True
                    self._emit("sensor.other.collision", types.SimpleNamespace(other_actor=ob, frame=self.frame))
        # lane invasion: car edge crosses a painted line
        lines = [LANE_W / 2, -LANE_W / 2, -1.5 * LANE_W]
        side = tuple(np.sign(np.array([ey - 0.95, ey + 0.95])[:, None] - np.array(lines)[None, :]).ravel())
        if self._lane_side.get("s") is not None and side != self._lane_side["s"]:
            self._emit("sensor.other.lane_invasion", types.SimpleNamespace(crossed_lane_markings=[], frame=self.frame))
        self._lane_side["s"] = side

    def _emit(self, type_id, event):
        for s in self.actors:
            if isinstance(s, Sensor) and s.type_id == type_id and s.is_listening:
                s.callback(event)

    def _sensor_data(self, s):
        if s.type_id == "sensor.camera.rgb":
            return self._camera(s)
        if s.type_id == "sensor.lidar.ray_cast":
            return self._lidar(s)
        return None

    def _camera(self, s):
        from lanebot.perception.camera_geometry import CameraModel
        key = s.id
        if key not in self._renderers:
            cam = CameraModel(int(s.attrs["image_size_x"]), int(s.attrs["image_size_y"]), float(s.attrs["fov"]),
                              s.tf.location.z, s.tf.rotation.pitch)
            self._renderers[key] = RoadRenderer(cam, seed=key)
        r = self._renderers[key]
        p = s.parent.tf
        yaw = math.radians(p.rotation.yaw)
        cx = s.tf.location.x
        def lines(X, Y):
            wx = p.location.x + math.cos(yaw) * (X + cx) - math.sin(yaw) * Y
            wy = p.location.y + math.sin(yaw) * (X + cx) + math.cos(yaw) * Y
            self._wx = wx
            return [wy - LANE_W / 2, wy + LANE_W / 2, wy + 1.5 * LANE_W]
        dashed = lambda k, X: (k != 1) | ((self._wx % 12) < 6)
        img = r.render(lines, dashed)
        h, w = img.shape[:2]
        bgra = np.concatenate([img, np.full((h, w, 1), 255, np.uint8)], axis=2)
        return types.SimpleNamespace(raw_data=bgra.tobytes(), width=w, height=h, frame=self.frame)

    def _lidar(self, s):
        p = s.parent.tf
        yaw = math.radians(p.rotation.yaw)
        mz, mx = s.tf.location.z, s.tf.location.x
        rng = float(s.attrs.get("range", 60))
        xs, ys = np.meshgrid(np.arange(2.0, rng, 0.5), np.arange(-12, 12, 0.4))
        pts = [np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)]       # vehicle frame road
        for ob in self.obstacles():
            o, e = ob.get_location(), ob.bounding_box.extent
            dx, dy = o.x - p.location.x, o.y - p.location.y
            vx = math.cos(yaw) * dx + math.sin(yaw) * dy                       # obstacle centre, vehicle frame
            vy = -math.sin(yaw) * dx + math.cos(yaw) * dy
            if vx - e.x <= mx:
                continue
            yy, zz = np.meshgrid(np.arange(vy - e.y, vy + e.y, 0.1), np.arange(0.05, 2 * e.z, 0.1))
            pts.append(np.stack([np.full(yy.size, vx - e.x), yy.ravel(), zz.ravel()], 1))
            g = pts[0]
            pts[0] = g[~((g[:, 0] > vx - e.x) & (np.abs(g[:, 1] - vy) < e.y + 0.3))]
        cloud = np.vstack(pts)
        cloud = cloud[np.hypot(cloud[:, 0] - mx, cloud[:, 1]) <= rng]
        sensor_frame = cloud - np.array([mx, s.tf.location.y, mz])
        data = np.concatenate([sensor_frame, np.ones((len(sensor_frame), 1))], 1).astype(np.float32)
        return types.SimpleNamespace(raw_data=data.tobytes(), frame=self.frame)


class Client:
    instances = []
    map_kwargs = {}
    lights = []

    def __init__(self, host="localhost", port=2000, worker_threads=0):
        self.world = World(Map(**Client.map_kwargs))
        Client.instances.append(self)

    def set_timeout(self, t):
        pass

    def get_world(self):
        return self.world

    def load_world(self, name):
        return self.world

    def apply_batch_sync(self, cmds, do_tick=False):
        for _, actor in cmds:
            actor.destroy()


def install(spawn_y=0.0, spawn_yaw=0.0, lights=None):
    """Register this module as `carla` and set the ego start pose.
    lights: [(stop_x, [(t_from, "Red"), (t_green, "Green"), ...]), ...]"""
    Client.map_kwargs = {"spawn_y": spawn_y, "spawn_yaw": spawn_yaw}
    Client.lights = list(lights or [])
    Client.instances.clear()
    sys.modules["carla"] = sys.modules[__name__]
