# Visualizations

Every figure is drawn by one `draw_*` function of `eps_cis.export.figures` on axes the caller
provides, so the exports, the article and the desktop application show the same drawings
(ADR-020). R is a blue square, D a vermilion circle; ε-close objects are green circles, ε-far
objects purple triangles; the spheres that hold Sᵢ are gold — no meaning rests on colour alone
(ADR-021). The figures below come from the default experiment (`scripts/doc_figures.py`).

## The 2-D map

![The six objects on the 2-D map](images/figures/map.png)

Classical MDS of ρ, every axis oriented so that the target y increases along it (ADR-023); it only
shows the arrangement — every computation uses ρ itself. *Charts* of the six-object example; `figures/map`.

## Step 1: ε, g and r

![ε-windows](images/figures/windows.png)

The ε-window [y − ε, y + ε] of every object: two objects are ε-close when each lies in the other's
window. `figures/windows`.

![r in the Step 2 order](images/figures/radii.png)

The radius of compactness r(Sᵢ) of every object in the Step 2 order (r ascending); S₅ has g = 1
and r = 0 and never enters the queue. `figures/radii`.

![The sphere of S₁](images/figures/object-1.png)

The sphere of influence of S₁: the other objects at their true distance ρ/ρ_max, in neighbour
order clockwise from the top; the sphere passes through the farthest ε-neighbour (S₄, "= r"), and
two ε-far objects lie inside it (ADR-022). *Hyperspheres (Step 1)*; `figures/object-1`.

![Neighbourhood strips](images/figures/strips.png)

Every centre in the Step 2 order with its neighbours at x = ρ and its radius r as a tick.
`figures/strips`.

## Steps 2–6: the iterations

![Iteration 1](images/figures/iteration-1.png)

Iteration 1: S₂ at the centre, every Sⱼ at ρ(Sⱼ, S₂) with its sphere of radius |r(Sⱼ)|; the gold
spheres hold S₂ and form L = {S₁, S₂, S₃, S₄} (Step 5b). *Hyperspheres (Iterations)*;
`figures/iteration-t`, and `figures/iteration-spheres.gif` animates every iteration.

![Iteration 2](images/figures/iteration-2.png)

Iteration 2: S₆; S₂ is blocked (dotted); S₃ and S₄ fall to g = 1 and move to R.

![The sizes of D and R](images/figures/sizes.png)

|D| and |R| after every iteration. *Charts*; `figures/sizes`.

## Analyses

![The readings](images/figures/readings.png)

|R| and |D| under the 16 readings on the six objects (`eps-cis readings`).

![The k sweep](images/figures/sweep.png)

|R|/m against k on all 333 penguins under both ε formulas (`eps-cis sweep penguins-333`): with
"+" (the literal formula) small k make every pair ε-close.

![The evaluation](images/figures/evaluation.png)

Cross-validated MAE of R and D as k-NN training samples relative to all objects (log scale), with
the 5–95 % band of random subsets of the same sizes and the seven baselines of the article as one
series, a tick per method (`eps-cis evaluate penguins-333 --baselines all` before CRDISA joined;
ADR-028, ADR-030, ADR-039).
