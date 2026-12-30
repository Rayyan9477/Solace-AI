"""The commands of the owner's AWS tool (WS-03.F9). In PowerShell, in the root of the repository:

    .venv\\Scripts\\python.exe -m deploy.aws init                      make the settings file
    .venv\\Scripts\\python.exe -m deploy.aws preflight [--for STEP]    what is ready and what is missing
    .venv\\Scripts\\python.exe -m deploy.aws stack grant|mail|host|watch [--plan | --execute CHANGE_SET]
    .venv\\Scripts\\python.exe -m deploy.aws check-grant               does the grant allow exactly what it should?
    .venv\\Scripts\\python.exe -m deploy.aws models [--profile-id ID | --try ID [--apply]]
    .venv\\Scripts\\python.exe -m deploy.aws secrets-shell             make and change the encrypted file
    .venv\\Scripts\\python.exe -m deploy.aws smtp-credentials [--apply]
    .venv\\Scripts\\python.exe -m deploy.aws ship --rev COMMIT [--apply]
    .venv\\Scripts\\python.exe -m deploy.aws session                   open a shell on the host
    .venv\\Scripts\\python.exe -m deploy.aws status                    how the host is
    .venv\\Scripts\\python.exe -m deploy.aws replace-host [--plan | --execute CHANGE_SET]

Without --plan, --execute or --apply a command that changes something in AWS only shows what it would do.
Exit codes: 0 done; 1 something is missing or failed; 2 bad arguments; 3 stopped before a change was made or finished.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from importlib.util import find_spec
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deploy.aws.calls import App

STOPPED = 3
PACKAGES = {"boto3": "talks to AWS", "yaml": "reads the settings file and the templates"}
STEPS = ("grant", "mail", "host", "gate", "ship", "start", "pilot")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m deploy.aws", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name in ("init", "check-grant", "secrets-shell", "session", "status"):
        commands.add_parser(name, allow_abbrev=False)
    commands.add_parser("preflight", allow_abbrev=False).add_argument("--for", dest="stage", choices=STEPS)
    stack = commands.add_parser("stack", allow_abbrev=False)
    stack.add_argument("stack", choices=("grant", "mail", "host", "watch"))
    for one in (stack, commands.add_parser("replace-host", allow_abbrev=False)):
        way = one.add_mutually_exclusive_group()
        way.add_argument("--plan", action="store_true", help="make the plan and show it")
        way.add_argument("--execute", metavar="CHANGE_SET", help="run the plan that was shown")
    models = commands.add_parser("models", allow_abbrev=False)
    which = models.add_mutually_exclusive_group()
    which.add_argument("--profile-id", metavar="ID", help="the two settings of this inference profile")
    which.add_argument("--try", dest="try_id", metavar="ID", help="one made-up question to this model, with the admin profile")
    ship = commands.add_parser("ship", allow_abbrev=False)
    ship.add_argument("--rev", required=True, metavar="COMMIT")
    for one in (models, commands.add_parser("smtp-credentials", allow_abbrev=False), ship):
        one.add_argument("--apply", action="store_true", help="do it, and not only show it")
    return parser


def _run(args: argparse.Namespace, app: App) -> int:
    from deploy.aws import preflight, settings, ship, sops_shell, stacks

    if args.command in ("stack", "replace-host"):
        key = args.stack if args.command == "stack" else args.command
        if args.plan:
            return stacks.plan(app, key)
        return stacks.dry(app, key) if args.execute is None else stacks.execute(app, key, args.execute)
    plain: dict[str, Callable[[], int]] = {
        "init": lambda: settings.init(app),
        "preflight": lambda: preflight.preflight(app, args.stage),
        "check-grant": lambda: stacks.check_grant(app),
        "models": lambda: stacks.models(app, profile_id=args.profile_id, try_id=args.try_id, apply=args.apply),
        "secrets-shell": lambda: sops_shell.secrets_shell(app),
        "smtp-credentials": lambda: sops_shell.smtp_credentials(app, apply=args.apply),
        "ship": lambda: ship.ship(app, rev=args.rev, apply=args.apply),
        "session": lambda: ship.session(app),
        "status": lambda: preflight.status(app),
    }
    return plain[args.command]()


def main(argv: Sequence[str] | None = None, *, app: App | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_:     # argparse has said what is wrong
        return exit_.code if isinstance(exit_.code, int) else 2
    say = app.say if app else print
    if missing := [name for name in PACKAGES if find_spec(name) is None]:
        for name in missing:
            say(f"missing: the Python package {name}. It {PACKAGES[name]}.")
        say("Start the tool with the Python of the repository: .venv\\Scripts\\python.exe -m deploy.aws. When there is none, make it first: the first block "
            "of infrastructure/aws-staging/DEPLOY.md, \"The order for the owner\".")
        return STOPPED

    from deploy.aws.calls import App, Stop

    app = app or App()
    try:
        return _run(args, app)
    except Stop as stop:
        app.say(f"STOP: {stop}")
    except KeyboardInterrupt:
        app.say("STOP: you ended the command. What AWS has begun goes on; look at it: python -m deploy.aws status")
    except Exception as error:      # never a traceback, and no text of an error that could hold a value
        app.say(f"STOP: something unexpected happened in the tool ({type(error).__name__}). Repeat the command once; when it happens again, "
                "tell the person who helps you this line and the command")
    return STOPPED


if __name__ == "__main__":
    sys.exit(main())
