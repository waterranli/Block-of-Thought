"""An empty-handed swimmer must search for shore before scanning construction sites."""
import unittest

from harness.agent_v4.skills_world import explore_move


class OpenWater:
    def __init__(self):
        self.pos=[.5,62.2,.5]
        self.calls=[]

    def call(self,path,body=None,**kwargs):
        self.calls.append((path,body))
        if path=="/status":
            return {"result":{"pos":self.pos[:],"ready":True,"alive":True,
                              "in_water":True,"submerged":False,"on_ground":False,
                              "dimension":"overworld","health":19}}
        if path=="/get_block":
            return {"result":{"name":"water" if body["pos"][1]<=63 else "air"}}
        if path=="/find_blocks":
            return {"result":{"blocks":[]}}
        if path in ("/posture","/control"):
            return {"result":{}}
        raise AssertionError(path)


class ShoreFirstTests(unittest.TestCase):
    def test_shore_search_precedes_large_local_probe_scan(self):
        mc=OpenWater()
        obs={"player":{"pos":mc.pos[:],"in_water":True,
                       "submerged":False,"dimension":"overworld"},"inventory":{}}
        result=explore_move(mc,obs,{"direction":"up","steps":2})
        self.assertFalse(result["ok"])
        paths=[path for path,_ in mc.calls]
        self.assertIn("/find_blocks",paths)
        self.assertLessEqual(paths[:paths.index("/find_blocks")].count("/get_block"),10)
        self.assertEqual(result["progress"].get("shore_candidates"),0)

    def test_known_dry_bank_reaches_swim_before_construction_search(self):
        class VisibleShore(OpenWater):
            def call(self,path,body=None,**kwargs):
                if path=="/find_blocks":
                    self.calls.append((path,body))
                    return {"result":{"blocks":[{"pos":[3,62,0]}]}}
                if path=="/get_block" and body["pos"][0]==3 and body["pos"][2]==0:
                    self.calls.append((path,body))
                    return {"result":{"name":"sand" if body["pos"][1]==62 else "air"}}
                if path=="/control":
                    self.calls.append((path,body))
                    self.pos[0]+=1
                    return {"result":{}}
                return super().call(path,body,**kwargs)

        mc=VisibleShore()
        obs={"player":{"pos":mc.pos[:],"in_water":True,
                       "submerged":False,"dimension":"overworld"},"inventory":{}}
        result=explore_move(mc,obs,{"direction":"up","steps":2})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["progress"].get("recovery_strategy"),"swim")
        self.assertGreater(mc.pos[0],.5)
        self.assertTrue(any(path=="/control" for path,_ in mc.calls))


if __name__=="__main__":
    unittest.main()
