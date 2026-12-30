# Production-readiness review (D-31)

What has to be true before real users and real health data. Until then only synthetic data is used.

- A box is ticked only when a file on the branch proves it. The line names that file.
- An open box says why it is open: `Ruling: <decision> - <why> - <cost if wrong>`. A Ruling is not a waiver. Unless it says
  otherwise, the item must be done before real users.
- A Ruling names its entry in the ledger (`docs/mvp/exec-state/ledger/progress.md`) by the time of the entry. A line marked
  `[proposed, not in the ledger yet]` is not a recorded decision: the controller records it and puts the time here.
- Never write a name, a phone number, an address, a key or a secret value here.
- The order of the owner's steps, with what each one needs, is the
  [first section of DEPLOY.md](../../infrastructure/aws-staging/DEPLOY.md#the-order-for-the-owner).

## Who is admitted

- [ ] The first real users are a named pilot cohort (D-31): the list is agreed, kept outside this repository, and only these users can get an account. The control is built (WS-14.F7): staging and production give an account only to an address that an operator admitted with `scripts.admissions` ([runbook](../runbooks/clinician-onboarding.md#5-admit-the-people-of-the-pilot)), and chat needs the statement that the person is 18 or older. Still open is who is on the list. Ruling: progress.md 2026-12-27T19:43:45 owner decision, open - who is admitted is not recorded - users arrive whom nobody chose or prepared.

## On-call coverage

- [ ] X-05: at least two on-call clinicians (primary and backup, with phone numbers) and the fallback mailbox are named and provisioned (D-13, `scripts/provision_clinician.py`). Ruling: blocks go-live (progress.md 2026-12-23T10:45:48) - without them a crisis alert reaches nobody - a person in crisis gets no human follow-up.

## BAAs

- [x] The AWS BAA is accepted in AWS Artifact and recorded before any real-user LLM feature is enabled. It covers Bedrock (D-04), SES (D-12) and the hosting services. The owner confirmed it on 2026-11-02: `docs/mvp/OPEN-ITEMS.md` (X-02). Portkey carries no real-user traffic (D-04).
- [ ] Any SMS provider is under a BAA before SMS is turned on for real users (D-12; SMS is off by default). Ruling: SMS stays off until a BAA is recorded - no SMS agreement is recorded on the branch - health data would reach a provider without one. (progress.md 2026-12-26T18:40:44)
- [ ] X-06: legal review of the consents (D-23), erasure and retention (D-24), this go-live gate (D-31) and the BAA scope (D-04, D-12). Ruling: progress.md 2026-12-27T19:43:45 open, blocks go-live (D-31) - no review is recorded - the product may process health data on a wrong legal basis.

## Clinical sign-off

The record is `docs/CLINICAL-VALIDATION.md`; its sign-off table is empty. Every crisis value in the product is provisional.

- [ ] X-15: a named clinician reviews lexicon v1 and the phrase set. Ruling: clinician sign-off comes after a small controlled launch (owner decision of 2026-12-23, progress.md 2026-12-23T10:45:48) - the pilot runs on the conservative defaults - a missed or a false crisis detection is found only after real users.
- [ ] X-04: clinician sign-off of D-05, D-06, D-21, D-22, D-28, D-29 and D-30. Ruling: clinician sign-off comes after a small controlled launch (owner decision of 2026-12-23, progress.md 2026-12-23T10:45:48) - the pilot runs on the conservative defaults - a clinical rule is wrong for the pilot users until the review.
- [ ] X-09: further pilot countries are listed, and each has crisis resources that a clinician verified, before its users join (D-29, R-22). Ruling: the pilot admits users in the US only until this is done - only the US resources are in the product - a user elsewhere gets only the generic crisis text, without a local number. (progress.md 2026-12-26T18:40:44)
- [ ] Tell the clinician who signs, and name in the privacy text for users, that a therapy session stays 14 days in the encrypted session store (WS-15.F3). Ruling: the 14 days are decided (progress.md 2026-12-26T06:52:49), telling people is still open - neither is recorded on the branch - users are not told how long their session is kept.

## Restore-drill evidence

Targets (D-09): at most 15 minutes of changes lost (RPO), service back within 4 hours (RTO).

- [x] The restore drill passes on local Docker, strict production profile, synthetic data: report `docs/mvp/exec-state/reports/WS-05.17-report.md`, run 3: RPO 130 s, RTO 83 s; a later run: RPO 132 s, RTO 98 s. Backup target: the local volume (`local`), not the off-host store. This is not evidence from the AWS host.
- [ ] X-01: the four policy files of `infrastructure/aws-staging/` are in the account (three attached to the gate user, the boundary only created) and the stack `solace-staging` exists. Ruling: owner action, done at the end of W5 and before the launch (progress.md 2026-12-24T13:40:41); the preflight stops with exit 3 without it (D-25) - AWS calls are refused today - neither the gate nor the off-host backup can be proven.
- [ ] A restore drill against the off-host S3 backup target on the AWS host, with report path, RPO and RTO. Ruling: progress.md 2026-12-27T19:43:45 waits for X-01 (D-09, D-25) - no off-host target exists yet - losing the host also loses the backups.

## Alert routing

- [x] On the local strict stack an alert goes through Alertmanager to the test mailbox (`tests/e2e/test_mvp_036_alert_delivery.py`; passed live in run 3 of `docs/mvp/exec-state/reports/WS-05.17-report.md`).
- [ ] The real Alertmanager receivers and the real mail relay are tested on the host (`docs/runbooks/alerting.md`). Ruling: progress.md 2026-12-27T19:43:45 waits for the staging host and X-03 - only the test mailbox was used - a page about an outage reaches nobody.
- [ ] X-03: the SES sending identity has DKIM, production access and SMTP credentials in the encrypted secrets file. Ruling: owner action, done at the end of W5 and before the launch (progress.md 2026-12-24T13:40:41); needs X-01 - SES is still in its sandbox - crisis alerts by mail are not delivered.
- [ ] An outside watcher raises an alarm when Prometheus, Alertmanager or the mail relay stops (the stack `solace-staging-watch`, DEPLOY.md 3 and 6.4): its mail is confirmed, its three alarms say `OK`, and one deliberate stop of Alertmanager sent a mail. Ruling: progress.md 2026-12-27T19:43:45 owner action before real users - the template exists, but nothing outside the stack watches them until it is deployed - a dead alert path stays unnoticed.

## Secrets rotation

SOPS and age (D-07): change the value in the environment's encrypted file, make a new commit, ship it, render on the host and
recreate the services. Never write a value or a private key here.

- [x] The rotation procedure is written: `docs/runbooks/secrets.md`, "Rotate a secret".
- [ ] X-07: one age key pair per environment; its public recipient and the escrow recipients are in the repository. Age recipient of the environment: none yet. Ruling: progress.md 2026-12-27T19:43:45 owner action - the escrow list is empty, so nothing can be shipped - a lost key loses every secret.
- [ ] A rotation was done on the environment with re-encrypt and redeploy. Last rotation date: none. Ruling: progress.md 2026-12-27T19:43:45 waits for X-07 and the staging host - the procedure has not run on a real environment - a leaked value cannot be replaced quickly.

## Rollback steps

The steps are in the [Rollback section of the deploy runbook](../runbooks/deploy.md#rollback); there is no second copy here.
Two things that a reader of this checklist has to know:

- Never render the older secrets file, also not after a later reboot: it brings back values that may have been revoked, and
  passwords that the database no longer has.
- A release that changed the database schema is taken back with a restore, with `--target-time` from before the first start
  of the new release. Every change after that time is lost, new crisis episodes included.

- [ ] The rollback steps above were rehearsed on the host. Ruling: progress.md 2026-12-27T19:43:45 waits for the staging host - they have never run, and the older release on a newer schema is untested - a bad release cannot be taken back in time.

## Build, CI and deploy checks

- [ ] The real image scan and SBOM of every image pass (`scripts/ci/supply_chain.py`, CI job "Supply chain"). Ruling: progress.md 2026-12-27T19:43:45 waits for CI or the owner's machine - the scan of all 12 images on 2026-12-29 (Trivy 0.77.0) left nothing with a fix in the services, migrate and sops-tools (15 findings without a fix are accepted until 2027-02-28), but the Alpine packages of pg-backup can only be built and scanned where dl-cdn.alpinelinux.org is reachable - an image with a known flaw ships.
- [ ] The first CI run of the new jobs is green (supply chain, IaC lint, images, end-to-end by manual dispatch). The gate excuses the `cfn-guard` cases only because "IaC lint" runs them; the one case that this job does not select starts the job's own step, so only a green job stands in for it. Ruling: progress.md 2026-12-27T19:43:45 open - no run is recorded - a broken job passes for a check.
- [ ] Access to the Anthropic models in Amazon Bedrock is open for the account in us-east-1, proved by one synthetic call (DEPLOY.md 0.3 and 0.4). Ruling: progress.md 2026-12-27T19:43:45 owner action before the LLM features are turned on - no file records it - every model call is refused at first use.
- [ ] X-08: the Bedrock model id is chosen from what the account offers and set at deploy (D-04), and the model passed the model check of DEPLOY.md 0.4 (all four calls end with `end_turn`, inside the time limits). Ruling: owner action, done at the end of W5 and before the launch (progress.md 2026-12-24T13:40:41); waits for X-01 - never guessed - the LLM features stay off.
- [ ] Before the first start on a database with data, the waiting orchestrator rows of `event_outbox` are looked at (WS-03.8). Ruling: progress.md 2026-12-27T19:43:45 owner step at the deploy - no such database exists yet - old events are published or lost unseen.
- [ ] Replacing the host on purpose was practised on AWS (DEPLOY.md 2.1). Ruling: progress.md 2026-12-27T19:43:45 waits for the staging host - nobody has tried it - an update that needs a new host fails while users are on it.
- [x] The names of the techniques that a person practised are encrypted like the other session content, and no event carries one (WS-15.F4): `tests/realinfra/therapy-service/test_ws_15_f4_technique_names_pg.py`, `services/therapy_service/tests/test_ws_15_f4_technique_names.py`.
- [ ] After the first start on a database with data, the therapy rows from before WS-15.F4 are sealed: `docker compose exec -T therapy-service /app/docker/entrypoint.sh python -m services.therapy_service.src.seal_technique_names` ends with `failed=0`. Ruling: progress.md 2026-12-27T19:43:45 owner step at the deploy - no such database exists yet - names in old rows stay readable in the database until their next write.

## Gate runs

The gate is `scripts\test\release_gate.ps1 -Rev <commit id> -Environment production`: every suite twice on the AWS staging
host, strict profile. It passes only when both runs are green with equal counts. A skipped test fails the gate unless
`EXCUSED_SKIPS` in `scripts/test/release_gate.py` names it with its reason; an expected failure (`xfail`) counts as a failure.

Record the commit id and the two run results that the script prints when it ends with `GATE PASSED`, nothing else. They are also
in `summary.json` in the folder it names; that copy on the workstation is the record, because the results in the bucket expire
after 14 days. A `release_gate.py run` started by hand is never the record, and a rehearsal (`-Rehearsal`, local Docker) is
labelled `REHEARSAL` and never counts.

| Date | Commit id | Run 1 (tests, failures, errors, skipped) | Run 2 (tests, failures, errors, skipped) |
|---|---|---|---|
| none yet | | | |

- [ ] The gate passed on the AWS staging host for the commit that is released. Ruling: progress.md 2026-12-27T19:43:45 waits for X-01 and the stack of the host (D-25, D-31); it needs no secret, so no age key either - it has never run - the release is unproven on the real host.
