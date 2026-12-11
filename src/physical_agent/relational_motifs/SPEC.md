# Pure Relational Dynamical Motif Learner

Module: `physical_agent.relational_motifs`. CLI: `pa rcd`. Spec v0.1.

$$
\text{data}\rightarrow\text{pure relations}\rightarrow\text{high-RCD motifs}\rightarrow\text{motifs of motifs}
$$

Nodes have no semantic type, coordinate, or stored scalar. Edges are
primitive relations. Graph isomorphism (1-WL certificate) is the state
equality test. `physical_validation` stays false.

## RCD

\[
\operatorname{RCD}(M)=\frac{\sum_v |R(v)|-|E(M)|}{|E(M)|}
\]

\(R(v)\) is the set of other nodes uniquely reachable from \(v\) in \(M\).
Cycles do not inflate the count. A motif is worth a unit when

\[
\Delta_{\mathrm{RCD}}(M)=\operatorname{RCD}(M)-\sum_i\operatorname{RCD}(M_i)>0.
\]

Unconstrained \(\max\operatorname{RCD}(G)\) prefers long chains. Data must
constrain allowable structure. This implementation therefore treats each
observation stream's lattice chain as a level-0 unit and runs ΔRCD
search on the **observation graph**. Adding contemporaneous lattice
couplings does not raise ΔRCD: the parts are already long chains.

## Provisional \(\Phi\) (open)

The spec leaves \(G\sim D\) unresolved. This implementation uses a
**rewrite-trace license**: two observation streams may gain a
contemporaneous coupling edge only if their quantized value-path length
changes agree more than a permutation null. That is not derived from the
axioms. It is the current stand-in so the learner cannot couple independent
noise just to raise RCD.

Value \(u\approx n\Delta u\) is a path of \(n\) primitive edges. Lattice
edges follow only the last (order) axis of an array so an arbitrary channel
index is not treated as space.

## Not claimed

This is not a trained world model, not equation discovery, not a recovered
brain law, and not proof that general learning reduces to \(\Delta_{\mathrm{RCD}}\).
The three synthetic tests try to **falsify** the strongest hypothesis on
tiny plants.

Schema: `franklin.relational_motifs.v0.1`.
