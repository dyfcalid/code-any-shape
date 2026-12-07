# Examples

Five shapes from the CAS-Bench test split, one per domain. `images/` holds the model's input, the canonical render of
each shape; `meshes/` holds the shape itself, for the mesh route (`cas generate examples/meshes/gear.glb`) and as the
reference for the Chamfer distance.

| File | Domain | Source | License |
|---|---|---|---|
| `gear` | PART (mechanical parts) | CADEvolve | Apache 2.0 |
| `phone-booth` | ARCH (architecture & furniture) | agent-written (this work) | CC BY 4.0 |
| `candlestick` | ITEM (household & personal items) | agent-written (this work) | CC BY 4.0 |
| `skateboard` | EQPT (equipment & vehicles) | agent-written (this work) | CC BY 4.0 |
| `penguin` | ORGA (organic & natural forms) | agent-written (this work) | CC BY 4.0 |

The agent-written shapes were made by the agentic synthesis pipeline of CAS-600K and are released under CC BY 4.0.
