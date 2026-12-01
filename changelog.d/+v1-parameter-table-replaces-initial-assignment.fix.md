In the PEtab v1 parameter mapping, a parameter table entry for a model
parameter with a non-numeric initial assignment (e.g., `k_base + 1`) now
replaces that initial assignment, as for numeric initial assignments and as
in PEtab v2. Previously, the initial assignment still applied in the model,
while condition table and measurement table references to the same
parameter used the parameter table value. **This changes the mapping, and
thus the results, for problems with such parameter table entries**
([#643](https://github.com/PEtab-dev/libpetab-python/pull/643))
