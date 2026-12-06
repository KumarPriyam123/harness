# Kaggle support request (2026-12-07)

Posted 2026-12-07 ~01:10 as a public reply (reworded for the forum) in
https://www.kaggle.com/discussions/product-feedback/757624#3565152. Not sent through kaggle.com/contact: that
form (Notebooks > "I'm having notebook connection issues") needs name, email and country typed in.

---

**Subject:** Batch GPU notebook runs stuck in "Queued" for up to 20 hours (username kumarpriyam123)

Hello Kaggle team,

My batch (Save & Run All / CLI push) GPU runs never leave "Queued". None of the GPU runs I submitted since 2026-12-06 has started.

Affected runs:
- `kumarpriyam123/modelreduction2`, Version 3: GPU T4 x2, submitted from the web UI on 2026-12-06 around 04:30 (my local time, UTC+5:30). It stayed queued about 20 h until I cancelled it on 2026-12-07.
- `kumarpriyam123/modelreduction2`, Version 4: pushed with the Kaggle CLI on 2026-12-06 around 14:50, GPU T4. Cancelled by me on 2026-12-07.
- `kumarpriyam123/modelreduction2`, Version 5: pushed with the CLI on 2026-12-06 around 19:30 with `--accelerator NvidiaTeslaP100` (the CLI moved it to the default T4). Still queued.
- `kumarpriyam123/modelreduction3`, Version 1: the same notebook pushed as a new notebook on 2026-12-07 around 00:50, GPU T4. Still queued.

While Versions 3 and 4 were queued, a new push failed with "Kernel push error: Maximum batch GPU session count of 2 reached". So queued runs that never start still use up my batch GPU slots.

To answer the question asked in the forum thread: the notebook is small. It downloads a 0.8B-parameter model from Hugging Face (about 2 GB, internet on), reads two private datasets of under 100 MB, and runs vLLM on the GPU. Memory use is modest. It uses a pinned environment (the docker image saved with the notebook). These same settings ran normally on Kaggle until 2026-12-04.

Could you please:
1. Clear any stuck sessions on my account, so cancelled and queued runs no longer hold batch GPU slots.
2. Tell me whether the queue problem is still ongoing, and whether a setting (pinned versus latest environment, T4 x2 versus a single T4) avoids it.
3. Confirm that no GPU quota was charged for runs that never started.

Thank you.
