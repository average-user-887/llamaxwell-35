# llamaxwell-35: change and model timeline

Dates are UTC. This is a reconstruction of verifiable public milestones, not a complete log of local experiments. “Co-credited” and “assisted by” report the source's attribution; neither identifies who pushed the branch. Unknown means the exact model was not recorded on the cited evidence.

| Date | Change and disposition | Recorded attribution |
| --- | --- | --- |
| Nov 10 | [Upstream snapshot import](https://github.com/average-user-887/llamaxwell-35/commit/212665de) and [provenance](https://github.com/average-user-887/llamaxwell-35/commit/8b7c8241); a project import, not original authorship of upstream code. | Claude Fable 5.2, co-credit; owner account in Git |
| Nov 10 | [DOWNX](https://github.com/average-user-887/llamaxwell-35/commit/897a09c9): optional MoE down-phase variants, exact 64-token replay, +1.17% / +1.01% tg128 in ABBA ×5; missed 3% gate. Branch result. [Separate verification packet](https://github.com/average-user-887/llamaxwell-35/commit/77f806cf). | Claude Opus 5.5, implementation; Claude Sonnet 5.5, verification (both co-credit) |
| Nov 12 | [BUNDLE1](https://github.com/average-user-887/llamaxwell-35/commit/84a34e3c), [BUNDLE2](https://github.com/average-user-887/llamaxwell-35/commit/041852a4), and [default-off integrations](https://github.com/average-user-887/llamaxwell-35/commit/f410f991). Bundle2 +3.03% warm / +2.86% d4k against E07 in the recorded comparison. | Claude Opus 5.5, co-credit |
| Nov 15 | [GDN row pairs](https://github.com/average-user-887/llamaxwell-35/commit/54efa6df): 1.13× operator microbenchmark, below 1.15× gate; not a serving win. | Claude Opus 5.5, co-credit |
| Nov 21 | [R3 experiment evidence](https://github.com/average-user-887/llamaxwell-35/commit/abee1c14): 80K warm exact configuration, 102.15→104.71 tok/s in recorded pair; another configuration diverged. Experimental branch evidence. | Gemini, assisted; variant unstated |
| Nov 26 | [R3 v5 release](https://github.com/average-user-887/llamaxwell-35/releases/tag/r3-v5-20261126), [release commit](https://github.com/average-user-887/llamaxwell-35/commit/2374e984): seven MTP1 changes; Top16 warmed greedy M6000 runs +1.95% at 16K / +2.17–2.19% at 40K, 6,336 exact generated IDs per arm in the reported comparison. | OpenAI Codex, assisted; variant unstated |
| Nov 27 | [v12 and v14 receipts](https://github.com/average-user-887/llamaxwell-35/commit/14040bb4): v5→v12 +3.02–3.06% at 65K warm in matched-clock runs; v13→v14 +0.09–0.35% at 2K with limited parity coverage. Documentation on main, not a new binary release. | Exact model not recorded on cited receipts |

The [R3 promotion commit](https://github.com/average-user-887/llamaxwell-35/commit/a09f14eb) records the owner account as author/committer. The later [vocabulary head change](https://github.com/average-user-887/llamaxwell-35/commit/ff82e875) and [v14 receipt publication](https://github.com/average-user-887/llamaxwell-35/commit/c08a7035) record `Codex` as author/committer, but not a specific model variant. Git author/committer fields do not independently prove who pushed the commits.

These are configuration-specific results, not a model leaderboard or a comparison with Pascal. See the [PR receipt template](../.github/pull_request_template.md) for recording future work.
