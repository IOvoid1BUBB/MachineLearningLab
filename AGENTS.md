# CarValueAI agent instructions

## Project scope

- This is an academic MVP. Keep implementations simple, readable and maintainable.
- Avoid overengineering and features outside the current task.
- Follow the shared contracts in `docs/data-contract.md`.
- Modify only files within the current task scope. Shared configuration is managed
  by the coordinator; Task 0 explicitly includes its setup.

## Language conventions

- Write source code, filenames, classes, functions and variables in English.
- Write technical documentation and GitHub Issues in English.
- Write the user interface in Polish.
- The existing `IMPLEMENTATION_PLAN.md` may remain in Polish.
- Commit messages must be in Polish and use the completed past tense.

## Git and repository rules

- All terminal commands must be compatible with Bash, including Git Bash.
- Do not create, delete or switch branches.
- Do not commit, push or create Pull Requests.
- Do not create, delete or modify GitHub Issues or GitHub Projects.
- Do not assign or change task assignees or assign people to modules.
- Do not change task statuses, priorities or deadlines.
- Do not add agent attribution to code, documentation or project history.
- Preserve existing user changes.

## Machine learning rules

- Never fabricate experiment results. Prevent data leakage and make experiments reproducible.
- Fit learned preprocessing only on training data or training folds.
- Fixtures and mocks are exclusively for development and tests.
- Track CSV datasets in `data/raw/` and `data/processed/` as requested by the team.
- Keep binary models and generated training artifacts out of Git.
- Predictions estimate historical listing prices, not current market or transaction prices.
