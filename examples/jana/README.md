# The cookbook of Jana2020

The examples of the Jana2020 cookbook are not copied here: they come only with a login at https://jana.fzu.cz, and without a licence that lets
others pass them on. With an account of your own:

1. Download the examples in the cookbook section of that page and unpack them.
2. `aperiodic import-jana` reads an example that has been worked through (`.m40`, `.m50`, `.m90` or `.m95`, and `.m41` for a powder):

       aperiodic import-jana NaNiFe.m50 job.yaml
       aperiodic refine job.yaml --plot

3. Compare with [`docs/checks.md`](../../docs/checks.md), "Structures opened from Jana": the R factors of both programs for its crystals,
   powders, modulated, composite, twinned and magnetic structures. All 126 structures of the examples can be read.

Projects of the same kinds to start with, on simulated data:

    aperiodic init try.yaml --example modulated      # or crystal, powder, magnetic
    aperiodic refine try.yaml --plot

and [`../modulated_magnet`](../modulated_magnet), a magnet with an incommensurate wave of its moments.
