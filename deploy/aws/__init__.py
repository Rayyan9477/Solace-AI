"""The owner's AWS tool, ``python -m deploy.aws`` (WS-03.F9): one settings file, a few commands, plain results.

``calls.py`` holds the list of every AWS call the tool can make; ``settings.py`` the owner's settings; ``stacks.py`` the
CloudFormation stacks, the check of the grant and the models; ``preflight.py`` what is ready and what is missing;
``ship.py`` the way of the code and of a person onto the host; ``sops_shell.py`` the shell for the secrets and the mail login.
Runbook: infrastructure/aws-staging/DEPLOY.md.
"""
