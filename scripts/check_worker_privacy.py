"""Exercise real local workers with disposable credentials and no user input."""

import asyncio
import json
import secrets
import tempfile
from pathlib import Path

import httpx
from companion.adapters import LocalDialogue, NemoRecognition
from companion.config import Config


async def main():
    with tempfile.TemporaryDirectory(prefix="ari-workers-") as directory:
        data = Path(directory)
        config = Config(data=data, token=secrets.token_urlsafe(32))
        dialogue, recognition = LocalDialogue(config), NemoRecognition(config, None)
        keys = {config.token}
        try:
            await dialogue.prepare("quiet")
            await recognition.prepare()
            async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                for worker in (dialogue.worker, recognition.worker):
                    if worker.token in keys or any(worker.token in arg for arg in worker.command):
                        raise RuntimeError("Worker keys must be private and distinct.")
                    keys.add(worker.token)
                    endpoint = worker.url + "/v1/models"
                    denied = await client.get(endpoint)
                    allowed = await client.get(endpoint, headers=worker.headers)
                    if denied.status_code not in (401, 403) or allowed.status_code != 200:
                        raise RuntimeError("A local worker failed its authorization check.")
        finally:
            await asyncio.gather(dialogue.close(), recognition.close())
        settings_file = data / "omlx/settings.json"
        settings = json.loads(settings_file.read_text())
        if any(settings["auth"].get(field) for field in ("secret_key", "api_key")):
            raise RuntimeError("Dialogue settings retained a runtime credential.")
        # Simulate an existing install which saved the old process credentials.
        for field in ("api_key", "secret_key"):
            settings["auth"][field] = secrets.token_urlsafe(32)
            keys.add(settings["auth"][field])
        settings_file.write_text(json.dumps(settings))
        dialogue = LocalDialogue(config)
        try:
            await dialogue.prepare("quiet")
            keys.add(dialogue.worker.token)
            async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                response = await client.get(
                    dialogue.worker.url + "/v1/models", headers=dialogue.worker.headers
                )
                if response.status_code != 200:
                    raise RuntimeError("The restarted worker rejected its new key.")
        finally:
            await dialogue.close()
        auth = json.loads(settings_file.read_text())["auth"]
        if any(auth.get(field) for field in ("secret_key", "api_key")):
            raise RuntimeError("The restarted worker retained a credential.")
        for path in data.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as source:
                tail = b""
                while chunk := source.read(65536):
                    value = tail + chunk
                    if any(key.encode() in value for key in keys):
                        raise RuntimeError("A local worker persisted a disposable credential.")
                    tail = value[-128:]
        print("PASS: both workers required distinct keys and kept them out of test files.")


if __name__ == "__main__":
    asyncio.run(main())
