# Versioned experiments

Use one commit on `main` per V number. Collect the implementation, training, tests, results, demos, and site source for that version locally. Commit and push them together after verification. Keep intermediate steps, scene batches, data shards, and upload retries out of the commit history.

Publish GitHub Pages from the finalized site source. If a transfer fails, retry the same revision. Preserve published history unless the owner explicitly requests a rewrite.
