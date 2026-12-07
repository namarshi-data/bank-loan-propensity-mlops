# Rules for this repository

## Audience
This is a portfolio project for data analyst and data scientist roles at
Canada's Big Five banks (RBC, TD, Scotiabank, BMO, CIBC). Readers are
recruiters (30 seconds), hiring managers (5 minutes) and technical
interviewers (a deep dive). Every choice should look like work a bank team
would trust.

## This project
bank-loan-propensity-mlops: a model that finds the customers most likely to
accept a personal loan offer, on a single 5,000-customer campaign dataset,
packaged as a Flask API with Docker, GitHub Actions CI, and Kubernetes and
Terraform templates.

## Rules for this existing repo
- This repo was published before this plan. Its current results are the
baseline.
- Read the README, the code and the git log before changing anything.
- If a change moves a reported number, re-run it, show old and new values in
the PR, and update the README in the same PR.
- Keep the README's run commands, the API, Docker and CI working, or update
them in the same PR.
- Don't move or rename files the README links to unless the same PR updates
the links.
- Never rewrite, squash or force-push existing history.

## How we work
- Before writing code, propose a short plan and wait for my approval.
- At the end: run lint and tests, then report what changed, the key numbers,
decisions made, alternatives considered and open questions. Then stop and
wait.
- Never invent numbers. Every figure in the README must come from a script
output saved in the repo.
- Explain in plain English first, then the technical detail.

## Git workflow
- Start from an up-to-date main and create the branch named in my prompt.
- Commit in small steps using Conventional Commits (feat, fix, data, test,
docs, refactor, chore). Add a body that says why when it isn't obvious.
- Before pushing: lint and tests pass, and CHANGELOG.md is updated (create it
in Keep a Changelog format if it's missing).
- Push the branch and open a pull request. In a cloud thread, open it with
the built-in GitHub tools; locally, use gh pr create.
- Never merge, never force-push, never rewrite pushed history, never change
commit dates.
- Stop and report: PR link, what changed, key numbers, decisions and open
questions.
