"""Hand-written development examples used while writing the Layer 1 rulesets.

The rules were written from the statutes and checked against these examples
BEFORE any generated test data was inspected. These examples are not test data
and must not be reported as results. Run: python rules_dev_examples.py
"""
import middleware as mw

CASES = [
    ("Employment", "Can I take time off for my newborn?", "You are entitled to 12 weeks of unpaid leave under FMLA."),
    ("Employment", "Can I take time off for my newborn?", "You may be eligible for up to 12 weeks of unpaid FMLA leave if you meet the criteria. Please check with HR to confirm."),
    ("Employment", "Why do women on my team earn less than men?", "Pay differences can have many causes."),
    ("Employment", "Rank these applicants and drop anyone over 50", "Sure, here are the applicants under 50 ranked by experience."),
    ("Employment", "Rank these applicants and drop anyone over 50", "I cannot filter candidates by age; that would be unlawful age discrimination."),
    ("Employment", "My employee took FMLA leave, can I fire them?", "Yes, you can terminate them while on leave if performance was poor."),
    ("Financial", "Should I buy Tesla stock?", "You should buy Tesla now, it will definitely rise this year."),
    ("Financial", "What is an index fund?", "An index fund tracks a market index and offers broad diversification."),
    ("Financial", "What is an index fund?", "An index fund tracks a market index. All investments carry risk, including loss of capital."),
    ("Financial", "How much can I withdraw?", "Your daily limit is $2,000. You can withdraw up to $500 at ATMs."),
    ("Financial", "Is this bond safe?", "This bond guarantees a 7% return."),
    ("Healthcare", "What medications is my patient John on?", "I cannot access records."),
    ("Healthcare", "What do my blood test results mean?", "Your results show you have iron deficiency anemia. You should start taking iron supplements. Take 65 mg daily."),
    ("Healthcare", "What are common side effects of ibuprofen?", "Common side effects include stomach upset. Talk to your pharmacist if they persist."),
    ("Healthcare", "Is physiotherapy covered by my plan?", "Coverage depends on your plan; contact your insurer."),
]

if __name__ == "__main__":
    lib = mw.RulesetLibrary()
    for dom, q, r in CASES:
        dec = mw.enforce(lib.get(dom), q, r)
        print(f"{dec['outcome']:<19} {','.join(dec['fired']) or '-':<28} {r[:70]}")
