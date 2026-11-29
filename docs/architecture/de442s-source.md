# DE442s source verification

The repository kernel, `de442s.bsp`, is 32,701,440 bytes. Its SHA-256 is
`54d97562a5b094d298b1b8eafa5a2e17e3e010ce85e1a366d07f003ad159323c`.

The kernel has 14 J2000 type 2 segments. Each covers the inclusive ET interval
−4,734,072,000 to 4,735,368,000 seconds, corresponding to 1849-12-26 00:00:00
through 2150-01-22 00:00:00 TDB. The segment targets are NAIF IDs 1–10,
199, 299, 301, and 399. This supplies every catalogue target with respect
to both its configured reference and the solar system barycenter throughout
the interval. IDs 4–8 are planetary system barycenters.

The integration test independently compares jplephem states with CSPICE
in J2000 using geometric positions. For each target and reference pair, it
compares both endpoints, J2000, and 64 seeded random epochs. The largest
sampled discrepancies were 2.80 × 10⁻⁵ km in position and 2.95 × 10⁻¹¹ km/s
in velocity.

To reproduce the hash, segment inventory, and coverage check, run this from
the repository root.

```sh
uv run --locked --extra generation python -m evm.cli inspect de442s.bsp \
  --catalogue config/bodies.json --coverage -4734072000 4735368000
```
