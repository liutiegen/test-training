# Checklist: stage2

generated: 2026-12-03T11:06:37Z

| id | severity | check | result | evidence |
|---|---|---|---|---|
| S2-01 | blocking | 镜像 tag 已存在于 ACR | PASS | `796295958000,"Tag":"train-v3"},{"Status":"NORMAL","ImageCreate":1796295182000,"ImageSize":10423032763,"Digest":"754ab779d989ad60c0c3934f1bfc430f6e05dfa17d1d377b` |
| S2-02 | blocking | 构建记录为 SUCCESS | PASS | `epoName":"repo-training"}},{"EndTime":1796295190000,"StartTime":1796294835000,"BuildStatus":"SUCCESS","BuildRecordId":"01A23B83-FC1A-5586-93B3-81794F731478","Im` |

blocking failures: 0