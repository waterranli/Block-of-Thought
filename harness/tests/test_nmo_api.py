"""Deterministic unit tests of v1.3 without a Minecraft account or game writes."""
import json
import unittest
from unittest.mock import Mock
from nmo_api import MinecraftAPI, APIError


class FakeResponse:
    def __init__(self, code=200, payload=None):
        self.status_code = code
        self._payload = payload
        self.ok = 200 <= code < 400
        self.reason = "OK" if self.ok else "unauthorized"

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if not self.responses:
            raise AssertionError("No fixture response available")
        return self.responses.pop(0)


class APIV13Tests(unittest.TestCase):
    def test_status_envelope(self):
        session=FakeSession(FakeResponse(payload={"ok":True,"ms":6,"result":{"ready":True,"pos":[1,65,2],"busy":None}}))
        c=MinecraftAPI(token="test-token",session=session)
        self.assertEqual(c.status()["pos"],[1,65,2])
        self.assertEqual(session.calls[0][2]["headers"]["Authorization"],"Bearer test-token")

    def test_business_error_http200(self):
        c=MinecraftAPI(token="x",session=FakeSession(FakeResponse(payload={"ok":False,"ms":12,"error":{"code":"path_not_found","message":"No path","pos":[0,60,0]}})))
        with self.assertRaises(APIError) as err: c.status()
        self.assertEqual(err.exception.code,"path_not_found")
        self.assertEqual(err.exception.context["pos"],[0,60,0])

    def test_unauthorized_http401(self):
        c=MinecraftAPI(token="bad",session=FakeSession(FakeResponse(401,{"ok":False,"error":{"code":"unauthorized","message":"Bearer token required"}})))
        with self.assertRaises(APIError) as err: c.inventory()
        self.assertEqual(err.exception.code,"unauthorized")
        self.assertEqual(err.exception.http_status,401)

    def test_anonymous_request_blocked(self):
        s=FakeSession()
        c=MinecraftAPI(token="",session=s)
        with self.assertRaises(APIError) as ctx: c.status()
        self.assertEqual(ctx.exception.code,"missing_token")
        self.assertEqual(s.calls,[])

    def test_invalid_nonjson(self):
        c=MinecraftAPI(token="x",session=FakeSession(FakeResponse(502,None)))
        with self.assertRaises(APIError) as ctx: c.status()
        self.assertEqual(ctx.exception.code,"invalid_response")

    def test_action_is_off_by_default(self):
        s=FakeSession()
        c=MinecraftAPI(token="x",session=s)
        for endpoint in ["dig","move_to","posture","window/view","connect","stop"]:
            with self.assertRaises(APIError) as ctx:c.action(endpoint,{})
            self.assertEqual(ctx.exception.code,"actions_disabled")
        self.assertEqual(s.calls,[])

    def test_read_post_works_without_action_flag(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"ms":12,"result":{"total":1,"blocks":[{"name":"oak_log","pos":[1,64,2],"dist":4}]}}))
        c=MinecraftAPI(token="x",session=s)
        result=c.find_blocks(types=["oak_log"],radius=32,limit=5)
        self.assertEqual(result["blocks"][0]["pos"],[1,64,2])
        method,url,kwargs=s.calls[0]
        self.assertEqual(method,"POST")
        self.assertTrue(url.endswith("/find_blocks"))
        self.assertEqual(kwargs["json"]["types"],["oak_log"])

    def test_events_sequence(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"result":{"last_seq":42,"events":[{"seq":42,"type":"hurt"}]}}))
        c=MinecraftAPI(token="x",session=s)
        result=c.events(since=41,limit=3)
        self.assertEqual(result["last_seq"],42)
        self.assertEqual(s.calls[0][2]["params"],{"since":41,"limit":3})

    def test_event_bounds_validation(self):
        c=MinecraftAPI(token="x",session=FakeSession())
        for args in [(-1,50),(1,0),(1,501),(True,5)]:
            with self.assertRaises(ValueError): c.events(*args)

    def test_coordinate_validation(self):
        self.assertEqual(MinecraftAPI._coord([100,64,-200]),[100,64,-200])
        for coord in [[1,2],[1,"y",3],[True,2,3]]:
            with self.assertRaises(ValueError): MinecraftAPI._coord(coord)

    def test_login_unwrapped_response_no_secret_echo(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"token":"ABCDEF","expires_at":"2026-11-11T00:00:00Z","bot_username":"TestAgent"}))
        c=MinecraftAPI(token="",session=s)
        summary=c.login("test-user","top-secret")
        self.assertEqual(c.token,"ABCDEF")
        self.assertNotIn("token",summary)
        self.assertEqual(summary["bot_username"],"TestAgent")
        self.assertNotIn("Authorization",s.calls[0][2]["headers"])

    def test_login_rate_limit_error(self):
        s=FakeSession(FakeResponse(429,{"ok":False,"error":{"code":"rate_limited","message":"Try later","retry_after_s":60}}))
        c=MinecraftAPI(token="",session=s)
        with self.assertRaises(APIError) as ctx:c.login("test-user","bad-pass")
        self.assertEqual(ctx.exception.context["retry_after_s"],60)

    def test_guard_busy_before_mutating(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"result":{"ready":True,"busy":"dig"}}))
        c=MinecraftAPI(token="x",session=s,allow_actions=True)
        with self.assertRaises(APIError) as ctx:c.action("move_to",{"pos":[1,2,3]})
        self.assertEqual(ctx.exception.code,"busy")
        self.assertEqual(len(s.calls),1)
        self.assertTrue(s.calls[0][1].endswith("/status"))

    def test_guard_wrong_server_before_mutating(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"result":{"ready":False,"busy":None}}))
        c=MinecraftAPI(token="x",session=s,allow_actions=True)
        with self.assertRaises(APIError) as ctx:c.action("dig",{"pos":[1,2,3]})
        self.assertEqual(ctx.exception.code,"not_ready")
        self.assertEqual(len(s.calls),1)

    def test_action_success_after_guard(self):
        s=FakeSession(
            FakeResponse(payload={"ok":True,"result":{"ready":True,"busy":None}}),
            FakeResponse(payload={"ok":True,"ms":20,"result":{"pos":[2,64,3]}}),
        )
        c=MinecraftAPI(token="x",session=s,allow_actions=True)
        self.assertEqual(c.action("move_to",{"pos":[2,64,3]})["pos"],[2,64,3])
        self.assertEqual([call[1].split("/")[-1] for call in s.calls],["status","move_to"])

    def test_posture_exception_nonlocking(self):
        s=FakeSession(FakeResponse(payload={"ok":True,"result":{"sneaking":True,"blocking":False}}))
        c=MinecraftAPI(token="x",session=s,allow_actions=True)
        self.assertEqual(c.action("posture",{"sneak":True})["sneaking"],True)
        self.assertEqual(len(s.calls),1)

    def test_unknown_endpoint_blocked(self):
        c=MinecraftAPI(token="x",session=FakeSession(),allow_actions=True)
        with self.assertRaises(ValueError):c.action("../admin",{})


if __name__=="__main__":
    unittest.main()
