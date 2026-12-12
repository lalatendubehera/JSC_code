# Test F on your Mac (E15/E16 follow-up)

The results of the paper already include Test F (`results/testF/`); this is only needed to
repeat that step after re-running E15/E16.

Test F reruns the greedy tunings of Easwaran and of Gu-Easwaran, but starts them from the
virtual deadlines of EVD's common scaling factor instead of from the periods. It only has
to run on the task sets that EVD (Tests A-E) rejected although U_B <= 1:
126 sets of E15 and 26 of E16. Everything else is read from your existing results.

1. Test F is already part of this package. Run it from the folder that holds the E15/E16
   per-set results in `results/cache` (as produced by `run_cpu.sh` or `run_gpu.sh`).

2. Optional check (2 min): `python3 -m pytest -q tests`  -> 35 passed

3. Run (keeps the Mac awake):

       caffeinate -i ./run_test_f.sh

   Progress: one line per task set, with the number admitted so far.
   E15 should take roughly 1 h on an M2 Pro; E16 several hours (its sets are the slowest ones).
   If it stops, run the same command again: finished sets are skipped.
   To run only E15 first: `caffeinate -i ./run_test_f.sh E15`

4. Send back the file `testF-results-<date>.zip` that it writes at the end.

5. To merge the Test F results into the E15/E16 records and rebuild their outputs:

       python3 merge_test_f.py --results results --testf results/testF
       python3 run_experiments.py --exp E15 E16 --sets 1000 --out results
