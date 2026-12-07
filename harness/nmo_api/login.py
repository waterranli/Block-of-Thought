"""Explicit one-shot login helper; never stores the skin-site password.

WARNING: Successful login automatically connects the Bot and invalidates the
token of any previous login for the same player profile.
"""
import argparse
import getpass
import os
import sys
import tempfile
from pathlib import Path
from .client import APIError, MinecraftAPI


def main():
    p=argparse.ArgumentParser(description="NMO skin account login (one request; no password persistence)")
    p.add_argument("--username",default="",help="Skin-site username, not Minecraft bot name")
    p.add_argument("--token-file",default="~/.config/aia-minecraft/token")
    a=p.parse_args()
    if not sys.stdin.isatty():
        print("Refusing login without interactive terminal; no credentials were read.",file=sys.stderr)
        return 2
    print("NOTE: A successful login will connect your Bot and revoke the previous token.")
    if input("Proceed once? [y/N]: ").strip().lower() not in ("y","yes"):
        return 0
    username=a.username or input("Skin-site username: ").strip()
    password=getpass.getpass("Skin-site password (hidden): ")
    if not username or not password:
        print("Missing credentials; no request sent.",file=sys.stderr)
        return 2
    api=MinecraftAPI(token="")
    try:
        metadata=api.login(username,password)
    except APIError as exc:
        print(f"Login failed: {exc.code} (HTTP {exc.http_status}). No automatic retries.",file=sys.stderr)
        return 1
    finally:
        password=""
    dest=Path(a.token_file).expanduser()
    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    os.chmod(dest.parent,0o700)
    fd,tmp=tempfile.mkstemp(prefix=".token-",dir=str(dest.parent))
    try:
        os.fchmod(fd,0o600)
        with os.fdopen(fd,"w") as f:
            f.write(api.token+"\n")
        os.replace(tmp,dest)
    finally:
        if Path(tmp).exists():
            Path(tmp).unlink()
    print("Authenticated; Bot auto-connect may take 5-10 seconds.")
    print("Bot profile:",metadata.get("bot_username","(not reported)"))
    print("Token saved privately (0600):",dest)
    print("For read-only tests run: python -m nmo_api.smoke_live --token-file",str(dest),"--observations")
    return 0

if __name__=="__main__":
    sys.exit(main())
