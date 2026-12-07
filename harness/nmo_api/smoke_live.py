"""NMO v1.3 safe live probe (no world mutations, login or automatic reconnect).

Without a token, checks network/TLS and expects a 401 from GET /status.
With a token, reads the assigned bot state, inventory and event cursor. Only if
status.ready is true, optionally samples find_blocks and advancements. No actions.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
import requests
from nmo_api import MinecraftAPI, APIError, DEFAULT_BASE_URL

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-url",default=DEFAULT_BASE_URL)
    p.add_argument("--token-file",default="",help="Optional private file containing token; never printed")
    p.add_argument("--observations",action="store_true",help="Also sample read-only POST observation endpoints when ready")
    args=p.parse_args()
    token=os.environ.get("MC_API_TOKEN","")
    if not token and args.token_file:
        path=Path(args.token_file).expanduser()
        if path.stat().st_mode & 0o077:
            raise PermissionError("Token file must have mode 0600; refusing to read it")
        token=path.read_text().strip()
    report={"at_utc":datetime.now(timezone.utc).isoformat(),"base_url":args.base_url,
            "auth_present":bool(token),"probes":[],"only_readonly":True}
    if not token:
        t=time.monotonic()
        try:
            response=requests.get(args.base_url+"/status",headers={"Accept":"application/json"},timeout=(8,20))
            body=response.json()
            report["probes"].append({"name":"anonymous_get_status","http":response.status_code,
                "error_code":((body.get("error") or {}).get("code")) if isinstance(body,dict) else None,
                "seconds":round(time.monotonic()-t,3)})
            assert response.status_code==401, "Expected authentication enforcement (401)"
        except Exception as exc:
            report["probes"].append({"name":"anonymous_get_status","failure":type(exc).__name__,"message":str(exc)[:180]})
    else:
        cli=MinecraftAPI(base_url=args.base_url,token=token,allow_actions=False)
        steps=[("status",cli.status)]
        state=None
        for name,fn in steps:
            t=time.monotonic()
            try:
                result=fn()
                state=result
                report["probes"].append({"name":name,"ok":True,"seconds":round(time.monotonic()-t,3),
                    "ready":result.get("ready"),"alive":result.get("alive"),
                    "busy":result.get("busy"),"dimension":result.get("dimension"),"pos":result.get("pos"),
                    "health":result.get("health"),"food":result.get("food")})
            except APIError as exc:
                report["probes"].append({"name":name,"ok":False,"code":exc.code,"status":exc.http_status})
        if state:
            calls=[("inventory",cli.inventory),("events",lambda:cli.events(since=0,limit=5))]
            if state.get("ready") and args.observations:
                calls.extend([("find_blocks",lambda:cli.find_blocks(radius=8,limit=5)),
                              ("advancements",lambda:cli.advancements())])
            for name,fn in calls:
                t=time.monotonic()
                try:
                    result=fn()
                    sample={"name":name,"ok":True,"seconds":round(time.monotonic()-t,3)}
                    if name=="inventory":
                        sample["item_types"]=len(result.get("items",[]))
                        sample["empty_slots"]=result.get("empty_slots")
                    if name=="events":
                        sample["events_count"]=len(result.get("events",[]))
                        sample["last_seq"]=result.get("last_seq")
                    if name=="find_blocks":
                        sample["block_total"]=result.get("total")
                        sample["scanned"]=result.get("scanned")
                    if name=="advancements":
                        sample["ready"]=result.get("ready")
                        sample["visible_count"]=len(result.get("advancements",[]))
                    report["probes"].append(sample)
                except APIError as exc:
                    report["probes"].append({"name":name,"ok":False,"code":exc.code,"status":exc.http_status})
    out=ROOT/"reports/nmo-api-live-smoke.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if all("failure" not in row and (row.get("ok") is not False) for row in report["probes"]) else 1

if __name__=="__main__":
    sys.exit(main())
