# typings/

Hand-written `.pyi` stubs for Isaac **compiled (`.so`) bindings** that `ty`
cannot introspect (pybind/boost-python modules ship no type info).

Mirror the import path under here, e.g.
`omni/isaac/dynamic_control/_dynamic_control.pyi`.

`scripts/gen_isaac_lsp.py` lists this dir in `ty.toml` extra-paths and also
copies each stub *beside* its real binding in the owning extension dir (a stub
on a separate path can't override a binding that lives inside a regular
package). Re-run the script after adding a stub.

Empty for now — add stubs here as `unresolved-import` warnings surface.
