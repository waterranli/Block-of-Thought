"""One session-scoped TTL cache for blocked entities and world blocks."""
import math
import time
from .resource_eval import resource_region
class UnreachableCache:
    def __init__(self, ttl=60, clock=time.monotonic, entities=None):
        self.ttl, self.clock = ttl, clock
        self.entities = entities if isinstance(entities, dict) else {}
        self.blocks, self.paths, self.origin = {}, {}, None
        self.active_task, self.dimension = None, None
        self.navigation = None
        self.last_dry = self.shore_target = None
        self.water_active, self.water_supports = False, set()
    def _expire(self):
        now = self.clock()
        for values in (self.entities, self.blocks):
            for key, deadline in list(values.items()):
                if deadline <= now:
                    values.pop(key, None)

    def reset(self):
        self.navigation = None
        self.last_dry = self.shore_target = None
        self.water_active = False
        self.water_supports.clear()
        self._reset_region()

    def _reset_region(self):
        self.entities.clear()
        self.blocks.clear()
        self.paths.clear()
        self.origin = self.active_task = None
    def position(self, pos):
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            return
        if self.origin is None:
            self.origin = tuple(pos)
        elif math.dist(self.origin, pos) > 12:
            task=self.active_task
            self._reset_region()
            self.active_task=task
            self.origin = tuple(pos)
    def navigation_goal(self, dimension=None):
        goal = self.navigation
        if goal and (self.clock()-goal["started"] > 300 or goal["attempts"] >= 24 or
                     goal.get("no_progress_attempts",0)>=4 or
                     dimension not in (None,"unknown") and goal["dimension"] not in (None,"unknown",dimension)):
            self.navigation = None
        return self.navigation
    def set_navigation(self, target, dimension):
        goal = self.navigation_goal(dimension)
        if not goal or goal["target"] != target:
            goal = {"target":list(target),"dimension":dimension,"started":self.clock(),
                    "attempts":0,"failed_attempts":0,"no_progress_attempts":0,
                    "best_distance":None,"status":"navigating"}
            self.navigation=goal
        return goal

    @staticmethod
    def _edge(start,target):
        # Approximate cell buckets, scoped to the local origin/dimension.
        return (tuple(math.floor(v/2) for v in start),
                tuple(math.floor(v/2) if v is not None else None for v in target))

    def path_blocked(self,start,target):
        now=self.clock()
        for key,entry in list(self.paths.items()):
            if entry["until"]<=now:
                self.paths.pop(key,None)
        return self._edge(start,target) in self.paths

    def mark_path(self,start,target,reason):
        key=self._edge(start,target)
        self.paths[key]={"until":self.clock()+45,"reason":reason,
                         "count":self.paths.get(key,{}).get("count",0)+1}
        if len(self.paths)>48:
            self.paths.pop(next(iter(self.paths)))
    def terrain_changed(self,pos,*,prepared=False):
        self.clear_paths()
        for key in list(self.blocks):
            if (key[0].startswith("access_candidate:") and math.dist(key[1],pos)<=6 or
                key[0].startswith("night_cut:") and math.dist(key[1],pos)<=2 or
                prepared and key[0].startswith("pickup_region:") and math.dist(key[1],resource_region(pos))<=2):
                self.blocks.pop(key,None)
    def clear_paths(self):
        self.paths.clear()
    def clear_blocks(self, name):
        for key in list(self.blocks):
            if key[0]==name:
                self.blocks.pop(key,None)

    def mark_entity(self, entity_id, ttl=None):
        if type(entity_id) is int:
            self.entities[entity_id] = self.clock() + (self.ttl if ttl is None else ttl)
    def mark_block(self, name, pos, ttl=None):
        if isinstance(name, str) and isinstance(pos, (list, tuple)) and len(pos) == 3:
            self.blocks[(name, tuple(pos))] = self.clock() + (self.ttl if ttl is None else ttl)

    def entity_blocked(self, entity_id):
        self._expire()
        return entity_id in self.entities
    def block_blocked(self, name, pos):
        self._expire()
        key = tuple(pos) if isinstance(pos, (list, tuple)) else ()
        return (name, key) in self.blocks or ("*", key) in self.blocks

    def active_entities(self):
        self._expire()
        return set(self.entities)


def cache_for(mc, pos=None):
    cache = getattr(mc, "_agent_v4_reachability", None)
    if cache is None or not hasattr(cache, "mark_block"):
        cache = UnreachableCache(entities=getattr(mc, "unreachable_entities", None))
        setattr(mc, "_agent_v4_reachability", cache)
        setattr(mc, "unreachable_entities", cache.entities)
    cache.position(pos)
    return cache
