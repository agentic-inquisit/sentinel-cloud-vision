"""Create the first admin, or promote an existing user to admin.

    ADMIN_PASSWORD=... python -m serving.create_admin <username> <email>

The password comes from ADMIN_PASSWORD, or an interactive prompt if unset, so
it never appears in shell history or process lists. Admin creation is
deliberately not available over HTTP.
"""

from __future__ import annotations

import getpass
import os
import sys

from fastapi import HTTPException

from serving.common import RoleEnum, UserExists, UserStore, require_env, validate_password


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    username, email = argv[0], (argv[1] if len(argv) == 2 else None)
    store = UserStore(require_env("DATABASE_URL"))
    store.check_schema()

    if store.get(username):
        store.set_role(username, RoleEnum.ADMIN)
        print(f"promoted existing user {username!r} to admin")
        return 0

    if email is None:
        print("an email is required to create a new admin", file=sys.stderr)
        return 2
    password = os.environ.get("ADMIN_PASSWORD") or getpass.getpass(f"password for {username}: ")
    try:
        validate_password(password)
    except HTTPException as exc:
        print(exc.detail, file=sys.stderr)
        return 1
    try:
        store.create(username, password, email, RoleEnum.ADMIN)
    except UserExists:
        print(f"username or email already exists: {username!r}", file=sys.stderr)
        return 1
    print(f"created admin {username!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
