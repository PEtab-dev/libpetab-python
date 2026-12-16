`petab.v2.models.bngl_model.parse_bngl`, `BnglEntities`, passing a
`BnglEntities` to `BnglModel`, and `BnglModel.model` are deprecated:
`BnglModel` reads models via `BNG2.pl`. Pass the model text to `BnglModel`,
and use `BnglModel.text` for the model text
([#663](https://github.com/PEtab-dev/libpetab-python/pull/663))
