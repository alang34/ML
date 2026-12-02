# Model roadmap

## v1.2 · Local and cross-region pressure attention

Use the existing six validation regions as the reporting baseline. Define inference regions from coordinates and wall geometry so context can be built without CFD target values.

| Region | Local context | Cross-region exchange |
| --- | --- | --- |
| Upstream | Incident flow and approach to the body | Forebody and outer flow |
| Fore, mid, and aft near-wall | Separate anchor sets for each section, with coverage of the first cell layers and the outer edge of the wall region | Adjacent wall sections, outer flow, and the downstream wake |
| Wake | Core, shear layer, and downstream recovery | Aft near-wall and outer flow |
| Outer flow | Freestream and the margins of the near-body and wake regions | All regions |

1. **Build fixed context for each case.** Select spatially distributed anchors once per region. Encode coordinates, Fourier features, wall distance, normals where available, and inflow speed. Share weights across speeds and build each case's context independently. The anchor set stays fixed when supervised points rotate.
2. **Encode local neighborhoods.** Use attention within each region to combine nearby anchor features. Pool these features into multiple learned tokens per region so a single average cannot erase thin layers or pressure extremes.
3. **Mix across the domain.** Start with two residual self-attention blocks over all regional tokens. Let every region exchange information and use relative position and region identity to distinguish nearby interfaces from long-range relationships. Compare against pooled tokens without self-attention to measure the added value of the blocks.
4. **Decode every query with both scales of context.** Let a coordinate query cross-attend to nearby anchors and the shared region tokens. Blend contributions smoothly across overlapping regions and predict a zero-initialized pressure correction. Use the same decoder for supervised points, wall queries, and momentum-stencil cells. Cache geometry and anchor indices and recompute learned context for each optimizer step.

Compare a geometry-aware pointwise MLP, local attention, pooled cross-region context, and the full attention stack on the same fixed holdout. Report pressure L2 and RMSE by speed, region, and wall distance, plus pressure-tail error, oscillation amplitude, epoch time, and peak memory. Check that query batching leaves predictions invariant, pressure-only and joint calls agree, interface profiles are smooth, and gradients through the stencil are finite.

## v1.3 · Full-field attention and mesh graphs

Extend the regional and global context to velocity. Compare local anchor attention with graph message passing over OpenFOAM owner–neighbor edges, with both variants sharing the same domain tokens. Decode the velocity correction as a vector potential, blend regional contributions before taking the scaled curl, and include derivatives of the query weights and the blend. Check continuity, wall slip, wake velocity, and residuals at regional interfaces. Use the same prediction path for on-mesh and off-mesh queries.

## v1.4 · Fourier neural operator across cases

Once additional complete CFD cases are available, compare the attention model with a Fourier neural operator on a regular latent grid. Map the irregular mesh onto the grid with a geometry-aware encoder, then decode back to arbitrary wall and volume queries. Hold out entire speeds or geometries and compare regional field errors, runtime, and memory.
