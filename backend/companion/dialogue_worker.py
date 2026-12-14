"""Run the pinned oMLX CLI with process-local authentication."""


def private_settings(data):
    # oMLX saves its entire settings object when generating an admin secret
    # or detecting network aliases. Keep both secrets out of those writes.
    auth = data.get("auth", {})
    return {**data, "auth": {k: v for k, v in auth.items() if k not in {"api_key", "secret_key"}}}


def main():
    from omlx.cli import main as serve
    from omlx.settings import GlobalSettings

    # Limit this adapter to the isolated worker. Preserve the runtime's atomic
    # writer and leave its in-memory request authentication unchanged.
    save_data = GlobalSettings._save_data

    def save_private(self, data):
        save_data(self, private_settings(data))

    GlobalSettings._save_data = save_private
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
