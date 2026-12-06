"""Run all 12 acceptance cases + 2 unseen cases through the agent (results cached in runs/)."""
import sys, time
import tower_site_agent as t

cases = t.load_test_cases() + t.UNSEEN_CASES
agent = t.build_agent()
for c in cases:
    t0 = time.time()
    try:
        r = t.run_case(c["test_id"], c["question"], c["site_id"], c["image_path"], agent=agent)
        print(f"{c['test_id']}: {time.time()-t0:5.0f}s models={r['models_used']} tools={r['tools_called']}", flush=True)
    except Exception as e:  # keep going; failed cases are simply not cached and can be re-run
        print(f"{c['test_id']}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
