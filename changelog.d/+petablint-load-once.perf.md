`petablint` reads each file of a PEtab problem only once. Previously, the
problem YAML file was read up to five times and, for PEtab v1, every table
and the model twice, which is slow for remote files. Missing or unreadable
files are now reported as errors instead of tracebacks in most cases
([#676](https://github.com/PEtab-dev/libpetab-python/pull/676))
