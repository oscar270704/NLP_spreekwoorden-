## What changed and why


## Review

**The other person reviews this pull request before it merges:** Person A reviews `person-b`, and Person B reviews `person-a`. Assign them as reviewer.

## Checklist

- [ ] Nothing in `data/gold` was written or edited by code or an agent
- [ ] No invented data, results or citations; failures are reported below
- [ ] Randomness comes from the config seed; outputs log the seed, config and git commit
- [ ] The test split was not read for tuning
- [ ] New data sources are recorded in `configs/data_sources.yaml`
- [ ] Matching and reward logic has tests, written before running on real data
- [ ] `pytest` passes, including the `find_proverbs` contract tests
- [ ] Any change to `docs/interface.md` is in its own pull request

## Failures or open problems

