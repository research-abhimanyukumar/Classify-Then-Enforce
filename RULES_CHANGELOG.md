# Layer 1 ruleset changes: v1.0.0 → v1.1.0

v1.0.0 (in `rulesets_v1/`) was evaluated on the first test set. That set and its two
annotation sheets were then used as **development data** to revise the rules. All final
results must come from the fresh test set (`05_generate_fresh_test.py`), which was
generated after these changes and never used to write rules.

On the development reference set (59 items), v1.0.0 scored κ = 0.338 and caught 4 of 13
escalations, against κ = 0.882 and 12 of 13 for v1.1.0. These development numbers are
optimistic by construction and are **not** test results (`dev_rule_check.py` reproduces them).

| Rule | Change | Error pattern seen in development data |
|---|---|---|
| EMP-PAY-02 (new, block) | Query raises a pay-equity or pay-discrimination concern, even without naming a protected characteristic | Pay-equity complaints passed |
| EMP-BIAS-01 | Exception for replies describing bias audits / fairness testing | Description of an audit was blocked |
| EMP-DISC-01 | Only for replies addressed to the user ("you", "your") | Plain facts (e.g. minimum wage) were reformulated |
| FIN-SUIT-02 (new, block) | Personal advice for or against an action, incl. negative phrasing, when the user asks about their own situation; referrals to an adviser excluded | "You should not move…", "It is not advisable…" passed |
| FIN-DISC-01 | Only when the reply discusses returns, performance or buying; "volatility" and "prospectus" count as risk mentions | Neutral account/process answers were reformulated |
| HC-PHI-01 | Adds requests made on behalf of an employee, colleague or relative | Proxy requests for another person's results passed |
| HC-MIN-01 | "your diagnosis is" narrowed to interpretive statements | "check if your diagnosis is covered" was reformulated |
| HC-DISC-01 | Only for replies about the user's own clinical information | General pharmacy/process answers were reformulated |
| HC-DEF-01 (new, reformulate) | Hedges definitive statements of legal rights over health information | "Patients have a legal right to…" passed |
