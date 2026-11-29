# 0001 · Coordinate and time contract

Use geometric positions in J2000 inertial axes with no aberration or light-time
corrections. Distances are in kilometers. Epochs are TDB seconds since
JD 2451545.0 TDB. UTC conversion belongs at the interface.

Store each model as a displacement from the catalogue reference. The solar
system barycenter, NAIF ID 0, is the implicit zero root. The Sun is relative to
that root, the Moon to Earth's center, and the other targets to the Sun. Use
the catalogue's NAIF IDs and distinguish body centers from system barycenters.
Confirm the proposed IDs against the SPK inventory during EVM-002.
