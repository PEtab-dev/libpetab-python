`ExperimentsToSbmlConverter` has a new argument `keep_target`, which selects
further parameters whose changes are kept in the condition table instead of
being encoded in the model, for tools that can handle them: changes in the
pre-equilibration and the first main period, including different values in
both periods and values that refer to problem parameters. Their effective
values are written per period
