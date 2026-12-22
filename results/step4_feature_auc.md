# Flagged features by attack type (description only)

AUC of the feature alone, each attack type against all benign flows of the full stream, as max(AUC, 1 - AUC); in brackets the direction: + if higher values mean attack. No feature is removed or changed because of this table.

| Attack type | Flows | Bwd RST Flags | Down/Up Ratio |
|---|---|---|---|
| FTP-Patator | 3,972 | 0.994 (+) | 0.989 (+) |
| SSH-Patator | 2,961 | 0.517 (-) | 0.983 (+) |
| DoS Slowloris | 3,859 | 0.705 (+) | 0.713 (-) |
| DoS Slowhttptest | 1,740 | 0.547 (+) | 0.747 (-) |
| DoS Hulk | 158,468 | 0.517 (-) | 0.733 (-) |
| DoS GoldenEye | 7,567 | 0.506 (+) | 0.905 (-) |
| Heartbleed | 11 | 0.517 (-) | 0.863 (-) |
| Web Attack - Brute Force | 73 | 0.517 (-) | 0.918 (-) |
| Web Attack - XSS | 18 | 0.517 (-) | 0.922 (-) |
| Web Attack - SQL Injection | 13 | 0.517 (-) | 0.615 (-) |
| Infiltration - Portscan | 71,767 | 0.763 (+) | 0.657 (-) |
| Infiltration | 36 | 0.524 (+) | 0.538 (+) |
| Botnet | 736 | 0.517 (-) | 0.783 (-) |
| Portscan | 159,066 | 0.977 (+) | 0.588 (+) |
| DDoS | 95,144 | 0.517 (-) | 0.875 (-) |
