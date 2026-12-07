"""Bounded safety probing before the initial hostile retreat."""
import math
import unittest

from harness.agent_v4.reflex import _terrain_checked_retreat, retreat_target


class TerrainWorld:
    def __init__(self, water_direct=False, water_everywhere=False, fail=False):
        self.calls=[]
        self.water_direct=water_direct
        self.water_everywhere=water_everywhere
        self.fail=fail

    def call(self,path,body=None,*,method="POST"):
        self.calls.append((path,body))
        if self.fail:raise RuntimeError("unavailable")
        assert path=="/get_block"
        x,y,z=body["pos"]
        wet=self.water_everywhere or self.water_direct and abs(x)<=2 and z>=6
        return {"result":{"name":"water" if wet else "grass_block" if y==63 else "air"}}


class RetreatProbeTests(unittest.TestCase):
    def test_water_retreat_prefers_verified_bank_away_from_hostile(self):
        class Shore(TerrainWorld):
            def call(self,path,body=None,*,method="POST"):
                if path=="/find_blocks":
                    self.calls.append((path,body))
                    return {"result":{"blocks":[{"pos":[-5,62,0]},
                                                {"pos":[5,62,0]}]}}
                if path=="/get_block":
                    self.calls.append((path,body))
                    return {"result":{"name":"air"}}
                raise AssertionError(path)

        w=Shore()
        obs={"player":{"pos":[.5,63,.5],"in_water":True}}
        mob=[{"pos":[-2,63,.5],"dist":2.5}]
        result=_terrain_checked_retreat(w,obs,mob)
        self.assertGreater(result["x"],0)
        self.assertEqual(result["z"],.5)
        self.assertTrue(any(path=="/find_blocks" for path,_ in w.calls))
        self.assertLessEqual(len(w.calls),17)

    def test_water_retreat_without_verified_bank_is_short(self):
        class NoBank(TerrainWorld):
            def call(self,path,body=None,*,method="POST"):
                return {"result":{"blocks":[]}}

        obs={"player":{"pos":[.5,63,.5],"in_water":True}}
        mob=[{"pos":[-2,63,.5],"dist":2.5}]
        r=_terrain_checked_retreat(NoBank(),obs,mob)
        self.assertIsNone(r)

    def setUp(self):
        self.obs={"player":{"pos":[.5,64,.5],"health":12}}
        self.mob=[{"pos":[.5,64,-2.5],"dist":3}]

    def test_dry_route_keeps_original_heading(self):
        w=TerrainWorld()
        self.assertEqual(_terrain_checked_retreat(w,self.obs,self.mob),
                         retreat_target(self.obs,self.mob,distance=8))
        self.assertEqual(len(w.calls),2)

    def test_wet_direct_endpoint_selects_dry_diagonal(self):
        w=TerrainWorld(water_direct=True)
        dest=_terrain_checked_retreat(w,self.obs,self.mob)
        self.assertGreater(abs(dest["x"]-.5),4)
        self.assertGreater(dest["z"],.5)
        self.assertLessEqual(len(w.calls),6)

    def test_all_wet_shortens_exposure(self):
        w=TerrainWorld(water_everywhere=True)
        dest=_terrain_checked_retreat(w,self.obs,self.mob)
        self.assertIsNone(dest)
        self.assertLessEqual(len(w.calls),8)

    def test_probe_failure_preserves_urgent_escape(self):
        w=TerrainWorld(fail=True)
        self.assertEqual(_terrain_checked_retreat(w,self.obs,self.mob),
                         retreat_target(self.obs,self.mob,distance=8))


if __name__=="__main__":
    unittest.main()
