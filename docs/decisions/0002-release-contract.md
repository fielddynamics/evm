# 0002 · Release contract

Release one versioned JSON file per body and a manifest that records file
hashes, sizes, and coverage. Per-body provenance records the source kernel
hash, code revision, configuration hash, seed, and fitting method. Report
local and resolved sampled errors independently. Include global metrics for
every target, Sun-relative metrics for planetary targets, and Earth-relative
metrics for the Moon.

The release schemas define document structure. Cross-field and cross-document
checks belong to the serializer and runtime. These checks include finite
values, ordered frequencies, valid interval bounds, matching hashes, reference
graph integrity, and enforcing aggregate release thresholds.
